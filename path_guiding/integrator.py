from dataclasses import dataclass

import drjit as dr
import mitsuba as mi
import torch

from integrators.lhs_rhs import (
    active_mask,
    ray_intersect_with_buv,
    vector3_to_torch,
)
from path_guiding.objective import forward_kl_loss
from path_guiding.vmf import VMFMixture


def _sync_drjit():
    sync = getattr(dr, "sync_device", None)
    if sync is None:
        sync = dr.sync_thread
    sync()


def _torch_1d(value, device):
    value = value.torch() if hasattr(value, "torch") else value
    return value.reshape(-1).to(device=device, dtype=torch.float32)


def _torch_2d(value, count, device):
    value = value.torch() if hasattr(value, "torch") else value
    if value.ndim == 2 and value.shape[0] == 2 and value.shape[1] == count:
        value = value.transpose(0, 1)
    return value.reshape(count, 2).to(device=device, dtype=torch.float32)


def _mi_vector3(value):
    value = value.detach().contiguous().to(dtype=torch.float32)
    return mi.Vector3f(
        mi.Float(value[:, 0]),
        mi.Float(value[:, 1]),
        mi.Float(value[:, 2]),
    )


def _mi_float(value):
    return mi.Float(value.detach().contiguous().to(dtype=torch.float32))


def _rgb_to_torch(value, count, device):
    return vector3_to_torch(value, count).to(
        device=device,
        dtype=torch.float32,
    )


def _bool_to_torch(value, device):
    value = value.torch() if hasattr(value, "torch") else value
    return value.reshape(-1).to(device=device, dtype=torch.bool)


@dataclass
class _StepRecord:
    weights: torch.Tensor
    kappa: torch.Tensor
    mean: torch.Tensor
    direction: torch.Tensor
    proposal_pdf: torch.Tensor
    bsdf_value: torch.Tensor
    factor: torch.Tensor
    transition: torch.Tensor
    trainable: torch.Tensor


@dataclass
class _PathBatch:
    steps: list
    terminal_radiance: torch.Tensor


class PathGuidingIntegrator(mi.SamplingIntegrator):
    """Path tracer with online vMF guiding and no next-event estimation.

    Smooth non-delta surfaces sample a 50/50 mixture of the BSDF and the
    network-predicted vMF mixture. Delta/null events always use the BSDF.
    During training frames, path records are retained and optimized after the
    frame has rendered. During render-only frames, the network is evaluated
    under ``torch.no_grad()`` and no records are retained.
    """

    def __init__(
        self,
        model,
        max_depth=10,
        guide_fraction=0.5,
        max_importance_weight=None,
        training_batch_size=262144,
    ):
        super().__init__(mi.Properties())
        if not 0.0 <= guide_fraction < 1.0:
            raise ValueError("guide_fraction must be in [0, 1)")
        self.model = model
        self.max_depth = int(max_depth)
        self.guide_fraction = float(guide_fraction)
        self.max_importance_weight = max_importance_weight
        self.training_batch_size = int(training_batch_size)

        self.collect_training = False
        self._path_batches = []

    @property
    def device(self):
        return next(self.model.parameters()).device

    def begin_frame(self, training=False, guide_fraction=None):
        self.collect_training = bool(training)
        if guide_fraction is not None:
            if not 0.0 <= guide_fraction < 1.0:
                raise ValueError("guide_fraction must be in [0, 1)")
            self.guide_fraction = float(guide_fraction)
        self._path_batches.clear()
        self.model.train(self.collect_training)

    def _predict(self, si, buv):
        return self.model(
            si,
            buv,
        )

    def _sample_vmf(self, mixture, sampler, count):
        component_sample = _torch_1d(
            sampler.next_1d(), self.device)
        direction_sample = _torch_2d(
            sampler.next_2d(), count, self.device)
        return mixture.sample(component_sample, direction_sample)

    def sample(
        self,
        scene: mi.Scene,
        sampler: mi.Sampler,
        ray: mi.Ray3f,
        medium: mi.Medium = None,
        active: bool = True,
    ) -> tuple[mi.Color3f, mi.Bool]:
        del medium

        ray = mi.Ray3f(ray)
        count = dr.width(ray.o)
        device = self.device
        training = self.collect_training
        records = []
        terminal = dr.zeros(mi.Color3f)
        throughput = mi.Color3f(1.0)
        result = mi.Color3f(0.0)
        active = mi.Bool(active)
        valid_ray = mi.Bool(scene.environment() is not None)
        bsdf_ctx = mi.BSDFContext()

        model_context = (
            torch.enable_grad()
            if training
            else torch.no_grad()
        )

        with model_context:
            # One extra intersection is used to collect emission after the
            # final allowed continuation segment.
            for depth in range(self.max_depth + 1):
                si, buv = ray_intersect_with_buv(scene, ray, active)
                valid = active & si.is_valid()

                emission = si.emitter(scene).eval(si)
                hit_emitter = valid & (
                    (emission.x != 0.0)
                    | (emission.y != 0.0)
                    | (emission.z != 0.0)
                )

                terminal = dr.select(hit_emitter, emission, terminal)
                result = dr.fma(
                    throughput,
                    dr.select(hit_emitter, emission, mi.Color3f(0.0)),
                    result,
                )

                if depth == self.max_depth:
                    break

                surface_active = active & valid & ~hit_emitter
                bsdf = si.bsdf()
                flags = bsdf.flags()
                smooth = surface_active & mi.has_flag(
                    flags, mi.BSDFFlags.Smooth)
                delta = mi.has_flag(flags, mi.BSDFFlags.Delta)
                null = mi.has_flag(flags, mi.BSDFFlags.Null)
                guideable = smooth & ~delta & ~null

                # Always consume the same random dimensions at every active
                # surface. This keeps the sampler sequence stable when the
                # guide is toggled.
                choose_guide = guideable & (
                    sampler.next_1d() < self.guide_fraction)
                bsdf_sample, bsdf_weight = bsdf.sample(
                    bsdf_ctx,
                    si,
                    sampler.next_1d(),
                    sampler.next_2d(),
                    active_mask(surface_active),
                )

                with torch.enable_grad() if training else torch.no_grad():
                    weights, kappa, theta, phi = self._predict(si, buv)
                    mixture = VMFMixture.from_spherical(
                        weights, kappa, theta, phi)
                    guide_local_t, guide_pdf_t = self._sample_vmf(
                        mixture, sampler, count)

                guide_local = _mi_vector3(guide_local_t)
                guide_value, guide_bsdf_pdf = bsdf.eval_pdf(
                    bsdf_ctx,
                    si,
                    guide_local,
                )

                bsdf_local_t = vector3_to_torch(
                    bsdf_sample.wo, count).to(
                        device=device,
                        dtype=torch.float32,
                    )
                bsdf_guide_pdf_t = mixture.prob(
                    bsdf_local_t.detach())

                guide_pdf_mi = _mi_float(guide_pdf_t)
                bsdf_guide_pdf_mi = _mi_float(bsdf_guide_pdf_t)
                alpha = mi.Float(self.guide_fraction)
                beta = mi.Float(1.0 - self.guide_fraction)

                guide_q = alpha * guide_pdf_mi + beta * guide_bsdf_pdf
                bsdf_q = alpha * bsdf_guide_pdf_mi + beta * bsdf_sample.pdf
                guide_q = dr.maximum(guide_q, mi.Float(1e-8))
                bsdf_q = dr.maximum(bsdf_q, mi.Float(1e-8))

                guide_factor = guide_value / guide_q
                bsdf_factor = (
                    bsdf_weight
                    * bsdf_sample.pdf
                    / bsdf_q
                )
                selected_factor = dr.select(
                    choose_guide,
                    guide_factor,
                    bsdf_factor,
                )
                selected_factor = dr.select(
                    guideable,
                    selected_factor,
                    bsdf_weight,
                )
                selected_local = dr.select(
                    choose_guide,
                    guide_local,
                    bsdf_sample.wo,
                )

                if training:
                    _sync_drjit()
                    selected_local_t = vector3_to_torch(
                        selected_local, count).to(
                            device=device,
                            dtype=torch.float32,
                        )
                    selected_fcos = dr.select(
                        choose_guide,
                        guide_value,
                        bsdf_weight * bsdf_sample.pdf,
                    )
                    records.append(
                        _StepRecord(
                            weights=mixture.weights,
                            kappa=mixture.kappa,
                            mean=mixture.mean,
                            direction=selected_local_t.detach(),
                            proposal_pdf=_torch_1d(
                                dr.select(
                                    choose_guide,
                                    guide_q,
                                    bsdf_q,
                                ),
                                device,
                            ).detach(),
                            bsdf_value=_rgb_to_torch(
                                selected_fcos,
                                count,
                                device,
                            ).detach(),
                            factor=_rgb_to_torch(
                                selected_factor,
                                count,
                                device,
                            ).detach(),
                            transition=_bool_to_torch(
                                surface_active,
                                device,
                            ).detach(),
                            trainable=_bool_to_torch(
                                guideable,
                                device,
                            ).detach(),
                        )
                    )

                throughput *= dr.select(
                    surface_active,
                    selected_factor,
                    mi.Color3f(1.0),
                )
                valid_ray |= (
                    surface_active
                    & ~mi.has_flag(
                        bsdf_sample.sampled_type,
                        mi.BSDFFlags.Null,
                    )
                )
                ray = si.spawn_ray(si.to_world(selected_local))
                active = surface_active

        if training:
            _sync_drjit()
            self._path_batches.append(
                _PathBatch(
                    steps=records,
                    terminal_radiance=_rgb_to_torch(
                        terminal,
                        count,
                        device,
                    ).detach(),
                )
            )

        return result, valid_ray

    def optimize(self, optimizer):
        if not self._path_batches:
            return None

        losses = []
        for batch in self._path_batches:
            suffix = batch.terminal_radiance
            for record in reversed(batch.steps):
                trainable = record.trainable & record.transition
                indices = torch.nonzero(trainable, as_tuple=False).flatten()

                if indices.numel():
                    if self.training_batch_size > 0 and (
                        indices.numel() > self.training_batch_size
                    ):
                        order = torch.randperm(
                            indices.numel(),
                            device=indices.device,
                        )[:self.training_batch_size]
                        indices = indices[order]

                    mixture = VMFMixture(
                        weights=record.weights[indices],
                        kappa=record.kappa[indices],
                        mean=record.mean[indices],
                    )
                    target = torch.sum(
                        record.bsdf_value[indices]
                        * suffix[indices],
                        dim=1,
                    )
                    losses.append(
                        forward_kl_loss(
                            mixture,
                            record.direction[indices],
                            target,
                            record.proposal_pdf[indices],
                            self.max_importance_weight,
                        )
                    )

                suffix = torch.where(
                    record.transition.unsqueeze(1),
                    record.factor * suffix,
                    suffix,
                ).detach()

        if not losses:
            self._path_batches.clear()
            return None

        optimizer.zero_grad(set_to_none=True)
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
        self._path_batches.clear()
        return float(loss.detach().cpu())


class NoNEEPathIntegrator(mi.SamplingIntegrator):
    """Pure BSDF path tracing without NEE, guiding, or Russian roulette.

    This is the reference integrator used by ``path_guiding/train.py
    --path``. It deliberately follows the same fixed-depth transport
    convention as ``PathGuidingIntegrator`` while removing all network and
    vMF work.
    """

    def __init__(self, max_depth=10):
        super().__init__(mi.Properties())
        self.max_depth = int(max_depth)

    def sample(
        self,
        scene: mi.Scene,
        sampler: mi.Sampler,
        ray: mi.Ray3f,
        medium: mi.Medium = None,
        active: bool = True,
    ) -> tuple[mi.Color3f, mi.Bool]:
        del medium

        ray = mi.Ray3f(ray)
        active = mi.Bool(active)
        throughput = mi.Color3f(1.0)
        result = mi.Color3f(0.0)
        valid_ray = mi.Bool(scene.environment() is not None)
        bsdf_ctx = mi.BSDFContext()

        # One extra intersection is performed to collect emission at the
        # final allowed path vertex, matching PathGuidingIntegrator.
        for depth in range(self.max_depth + 1):
            si = scene.ray_intersect(ray, active_mask(active))
            valid = active & si.is_valid()

            emission = si.emitter(scene).eval(si)
            hit_emitter = valid & (
                (emission.x != 0.0)
                | (emission.y != 0.0)
                | (emission.z != 0.0)
            )
            result = dr.fma(
                throughput,
                dr.select(hit_emitter, emission, mi.Color3f(0.0)),
                result,
            )

            if depth == self.max_depth:
                break

            surface_active = active & valid & ~hit_emitter
            bsdf = si.bsdf()
            bsdf_sample, bsdf_weight = bsdf.sample(
                bsdf_ctx,
                si,
                sampler.next_1d(),
                sampler.next_2d(),
                active_mask(surface_active),
            )

            throughput *= dr.select(
                surface_active,
                bsdf_weight,
                mi.Color3f(1.0),
            )
            valid_ray |= (
                surface_active
                & ~mi.has_flag(
                    bsdf_sample.sampled_type,
                    mi.BSDFFlags.Null,
                )
            )
            ray = si.spawn_ray(si.to_world(bsdf_sample.wo))
            active = surface_active

        return result, valid_ray
