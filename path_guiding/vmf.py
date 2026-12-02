from dataclasses import dataclass
import math

import torch


LOG_FOUR_PI = math.log(4.0 * math.pi)
LOG_TWO_PI = math.log(2.0 * math.pi)
KAPPA_EPS = 1e-4


def normalized_spherical_to_direction(theta, phi):
    """Convert normalized spherical coordinates to unit directions."""
    polar = theta * math.pi
    azimuth = phi * (2.0 * math.pi)
    sin_polar = torch.sin(polar)
    return torch.stack(
        (
            sin_polar * torch.cos(azimuth),
            sin_polar * torch.sin(azimuth),
            torch.cos(polar),
        ),
        dim=-1,
    )


def _vmf_component_log_pdf(direction, mean, kappa):
    direction = direction.unsqueeze(-2)
    cosine = torch.sum(direction * mean, dim=-1).clamp(-1.0, 1.0)

    safe_kappa = kappa.clamp_min(KAPPA_EPS)
    log_normalization = (
        torch.log(safe_kappa)
        - LOG_TWO_PI
        - torch.log1p(-torch.exp(-2.0 * safe_kappa))
    )
    concentrated = (
        safe_kappa * (cosine - 1.0) + log_normalization
    )
    uniform = torch.full_like(concentrated, -LOG_FOUR_PI)
    return torch.where(kappa > KAPPA_EPS, concentrated, uniform)


def _rotate_from_z(local_direction, mean):
    """Householder rotation that maps the positive Z axis to mean."""
    z_axis = torch.zeros_like(mean)
    z_axis[..., 2] = 1.0
    reflection_axis = z_axis - mean
    squared_norm = torch.sum(
        reflection_axis * reflection_axis,
        dim=-1,
        keepdim=True,
    )
    denominator = squared_norm.clamp_min(1e-12)
    reflected = local_direction - (
        2.0
        * reflection_axis
        * torch.sum(
            reflection_axis * local_direction,
            dim=-1,
            keepdim=True,
        )
        / denominator
    )
    return torch.where(
        squared_norm > 1e-12,
        reflected,
        local_direction,
    )


def _sample_component(mean, kappa, sample):
    safe_kappa = kappa.clamp_min(KAPPA_EPS)
    one_minus_y = (1.0 - sample[:, 1]).clamp_min(
        torch.finfo(sample.dtype).tiny)
    cos_theta = 1.0 + torch.log(
        (1.0 - one_minus_y) * torch.exp(-2.0 * safe_kappa)
        + one_minus_y
    ) / safe_kappa

    uniform_cos_theta = 1.0 - 2.0 * sample[:, 1]
    cos_theta = torch.where(
        kappa > KAPPA_EPS,
        cos_theta,
        uniform_cos_theta,
    ).clamp(-1.0, 1.0)

    azimuth = 2.0 * math.pi * sample[:, 0]
    sin_theta = torch.sqrt(
        (1.0 - cos_theta * cos_theta).clamp_min(0.0))
    local_direction = torch.stack(
        (
            torch.cos(azimuth) * sin_theta,
            torch.sin(azimuth) * sin_theta,
            cos_theta,
        ),
        dim=-1,
    )
    return _rotate_from_z(local_direction, mean)


@dataclass(frozen=True)
class VMFMixture:
    weights: torch.Tensor
    kappa: torch.Tensor
    mean: torch.Tensor

    def __post_init__(self):
        if self.weights.ndim != 2:
            raise ValueError("weights must have shape [N, K]")
        if self.kappa.shape != self.weights.shape:
            raise ValueError("kappa must have shape [N, K]")
        if self.mean.shape != (*self.weights.shape, 3):
            raise ValueError("mean must have shape [N, K, 3]")

    @classmethod
    def from_spherical(cls, weights, kappa, theta, phi):
        return cls(
            weights=weights,
            kappa=kappa,
            mean=normalized_spherical_to_direction(theta, phi),
        )

    def log_prob(self, direction):
        if direction.shape != (self.weights.shape[0], 3):
            raise ValueError("direction must have shape [N, 3]")
        log_components = _vmf_component_log_pdf(
            direction,
            self.mean,
            self.kappa,
        )
        log_weights = torch.log(
            self.weights.clamp_min(torch.finfo(
                self.weights.dtype).tiny)
        )
        return torch.logsumexp(
            log_weights + log_components,
            dim=-1,
        )

    def prob(self, direction):
        return torch.exp(self.log_prob(direction))

    def sample(self, component_sample, direction_sample):
        """Sample one direction per batch entry from the mixture."""
        if component_sample.shape != (self.weights.shape[0],):
            raise ValueError(
                "component_sample must have shape [N]")
        if direction_sample.shape != (self.weights.shape[0], 2):
            raise ValueError(
                "direction_sample must have shape [N, 2]")

        cdf = torch.cumsum(self.weights, dim=-1)
        cdf[:, -1] = 1.0
        component = torch.sum(
            component_sample.unsqueeze(-1) > cdf,
            dim=-1,
        ).clamp_max(self.weights.shape[1] - 1)

        batch = torch.arange(
            self.weights.shape[0],
            device=self.weights.device,
        )
        mean = self.mean[batch, component]
        kappa = self.kappa[batch, component]
        direction = _sample_component(
            mean, kappa, direction_sample)
        return direction, self.prob(direction)
