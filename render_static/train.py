import torch
import mitsuba as mi
import drjit as dr
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
import gc
import json
import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch_scatter import scatter

from integrators.lhs_rhs import *
from integrators.integrator import *
from dscene.dscene import DynamicScene
from dscene.sample import *
from model.helper import *
from utils.profiler import TrainingProfiler

CLEANUP_INTERVAL = 500


def render_img(scene, model, path):
    model.eval()
    integrator = LHSIntegrator(model)
    size = scene.sensors()[0].film().size()
    img: mi.TensorXf = dr.zeros(mi.TensorXf, (size[1], size[0], 3))
    
    for i in range(16):
        img += mi.render(scene, integrator=integrator, spp=1, seed=i + 2)
        dr.flush_malloc_cache()
    img = img / 16

    img = mi.Bitmap(img)
    img.write(path)

def render_error(scene, model, path, error):
    model.eval()
    integrator = ErrorIntegrator(model, torch.from_numpy(error))
    size = scene.sensors()[0].film().size()
    img: mi.TensorXf = dr.zeros(mi.TensorXf, (size[1], size[0], 3))
    
    for i in range(16):
        img += mi.render(scene, integrator=integrator, spp=1, seed=i + 2)
        dr.flush_malloc_cache()
    img = img / 16

    img = mi.Bitmap(img)
    img.write(path)

def render_level(scene, model, path, level):
    model.eval()
    integrator = LevelIntegrator(model, torch.from_numpy(level))
    size = scene.sensors()[0].film().size()
    img: mi.TensorXf = dr.zeros(mi.TensorXf, (size[1], size[0], 3))
    
    for i in range(16):
        img += mi.render(scene, integrator=integrator, spp=1, seed=i + 2)
        dr.flush_malloc_cache()
    img = img / 16

    img = mi.Bitmap(img)
    img.write(path)

def train(dscene, model, config, out_dir, profile_steps=0):
    M = config["rhs_samples"]
    batch_size = config["batch_size"]
    schedule_steps = config["steps"]
    steps = (
        min(schedule_steps, profile_steps)
        if profile_steps > 0
        else schedule_steps
    )
    lr = config["learning_rate"]
    loss_interval = config.get("loss_interval", 500)
    save_interval = config["save_interval"]

    subdivide_start = schedule_steps // 10
    subdivide_end = schedule_steps // 4
    subdivide_interval = max(
        1,
        (subdivide_end - subdivide_start)
        // max(1, model.spatial_encoding.max_subdivide_level),
    )
    adaptive_surface_start = schedule_steps // 4
    adaptive_surface_interval = schedule_steps // 20
    rhs_update_interval = schedule_steps * 3 // 20
    lr_update_interval = schedule_steps // 4

    indices = dr.arange(mi.UInt, 0, batch_size)
    indices = dr.repeat(indices, M)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    current_lr = lr
    loss_fn = get_loss_fn(config["loss"])
    writer = SummaryWriter()
    tqdm_iter = tqdm(range(steps))
    profiler = TrainingProfiler(steps) if profile_steps > 0 else None
    timer = profiler.measure if profiler is not None else lambda _: nullcontext()

    _, total_area, _, _ = compute_area(dscene.scene)
    fcnt = model.spatial_encoding.fcnt
    # print(model.spatial_encoding.embeddings.shape, model.spatial_encoding.vcnt)

    batch_loss = 0
    subdivide_surface_loss = np.zeros(fcnt, dtype=np.float32)
    subdivide_surface_var = np.zeros(fcnt, dtype=np.float32)
    batch_surface_loss = np.zeros(fcnt, dtype=np.float32)
    scene = dscene.scene

    l_sampler: mi.Sampler = mi.load_dict({"type": "independent"})
    r_sampler: mi.Sampler = mi.load_dict({"type": "independent"})

    for step in tqdm_iter:
        if profiler is not None:
            profiler.start_step(step)

        with timer("sample.surface"):
            model.train()
            optimizer.zero_grad(set_to_none=True)

            l_sampler.seed(step, batch_size)
            r_sampler.seed(step, batch_size * M)

            face_idx, sample_pdf, si_lhs, buv_lhs = model.spatial_encoding.sample_si(
                l_sampler.next_1d(), l_sampler.next_2d(), l_sampler.next_2d()
            )
            si_rhs = dr.gather(mi.SurfaceInteraction3f, si_lhs, indices)
            buv_rhs = dr.gather(mi.Point2f, buv_lhs, indices)

        with timer("render.lhs"):
            _, Le_lhs, out_lhs, valid_lhs = render_lhs(
                scene,
                None,
                si_lhs,
                buv_lhs,
                model,
                face_idx=face_idx,
                profiler=profiler,
            )
        with timer("render.rhs"):
            L_rhs, _, _, _, _ = render_rhs(
                scene, None, r_sampler, si_rhs, buv_rhs, model,
                profiler=profiler)

        with timer("train.prepare"):
            valid_lhs = valid_lhs.torch().bool()
            out_lhs[~valid_lhs] = 0.0
            lhs = Le_lhs.torch().transpose(0, 1) + out_lhs

            rhs = L_rhs.torch().transpose(0, 1)
            rhs = rhs.reshape(batch_size, M, 3)

            weight = (sample_pdf * total_area).reshape(-1, 1)
            loss_tensor = loss_fn(lhs, rhs, weight)
            loss = torch.mean(loss_tensor)
            loss_value = loss.item()
            batch_loss += loss_value

        with timer("train.backward"):
            loss.backward()
        with timer("train.optimizer"):
            optimizer.step()

        with timer("train.maintenance"):
            tqdm_iter.set_description(f"loss: {loss_value:.4f}")
            if step % CLEANUP_INTERVAL == CLEANUP_INTERVAL - 1:
                torch.cuda.empty_cache()
                dr.flush_malloc_cache()
                gc.collect()

        if config.get("use_subdivide", False) and step > subdivide_start and step < subdivide_end:
            with timer("adapt.subdivide"):
                ltensor = loss_tensor.mean(dim=1).detach()
                surface_loss = scatter(
                    ltensor, face_idx.to(torch.int64), dim=0, dim_size=fcnt, reduce="mean")
                surface_radiance = scatter(
                    lhs.norm(dim=1).detach(), face_idx.to(torch.int64), dim=0, dim_size=fcnt, reduce="mean")
                avg_area = model.spatial_encoding.avg_area()
                surface_loss = surface_loss * avg_area * torch.log(surface_radiance + 1)

                subdivide_surface_loss += surface_loss.cpu().numpy()
                square_diff = (ltensor - surface_loss[face_idx]) ** 2
                surface_var = scatter(
                    square_diff, face_idx.to(torch.int64), dim=0, dim_size=fcnt, reduce="mean")
                subdivide_surface_var += surface_var.cpu().numpy()

                subdivide_due = (
                    (step - subdivide_start) % subdivide_interval
                    == subdivide_interval - 1
                )
                if subdivide_due and model.spatial_encoding.finish_subdivide():
                    print("Finish subdivide ", step)
                elif subdivide_due:
                    value = subdivide_surface_loss.copy()
                    value_mean = value.mean()
                    value_std = value.std()
                    refinement_priority = np.zeros_like(
                        value, dtype=np.int32)
                    mask = (value > value_mean + 2 * value_std)
                    refinement_priority[mask] = np.floor(
                        (value - value_mean) / value_std - 1
                    )[mask]
                    refinement_priority = np.maximum(
                        refinement_priority, 0)
                    refined = model.spatial_encoding.update(
                        torch.from_numpy(refinement_priority).cuda())
                    if refined:
                        optimizer = torch.optim.Adam(
                            model.parameters(),
                            lr=current_lr,
                        )

                    # name = config["model_name"].split(".")[0]
                    # render_error(scene, model, out_dir + "/{}_mean_{}.exr".format(name, step), subdivide_surface_loss)
                    # render_error(scene, model, out_dir + "/{}_var_{}.exr".format(name, step), subdivide_surface_var)
                    # render_error(scene, model, out_dir + "/{}_error_{}.exr".format(name, step), value)
                    # test = np.zeros_like(value, dtype=np.int32)
                    # test[mask] = 1
                    # render_level(scene, model, out_dir + "/{}_mask_{}.exr".format(name, step), test)
                    # render_level(scene, model, out_dir + "/{}_level_{}.exr".format(name, step), new_level)

                    subdivide_surface_loss = np.zeros(fcnt, dtype=np.float32)
                    subdivide_surface_var = np.zeros(fcnt, dtype=np.float32)
                    # step_LR = torch.optim.lr_scheduler.StepLR(optimizer, steps // 3, 0.33)
        
        if step > adaptive_surface_start:
            with timer("adapt.surface"):
                ltensor = loss_tensor.mean(dim=1).detach()
                surface_loss = scatter(
                    ltensor, face_idx.to(torch.int64), dim=0, dim_size=fcnt, reduce="mean")
                batch_surface_loss += surface_loss.cpu().numpy()

                if step % adaptive_surface_interval == adaptive_surface_interval - 1:
                    new_sample_weight = (
                        batch_surface_loss / batch_surface_loss.sum()
                    )
                    sample_weight = (
                        0.5 * model.spatial_encoding.sample_weight
                        + 0.5 * new_sample_weight
                    )
                    sample_weight = np.maximum(sample_weight, 1e-8)
                    sample_weight = sample_weight / sample_weight.sum()
                    model.spatial_encoding.set_sample_weight(sample_weight)
                    batch_surface_loss = np.zeros_like(sample_weight)

        if step % loss_interval == loss_interval - 1:
            writer.add_scalar("loss", batch_loss / loss_interval, step)
            batch_loss = 0

        if step % save_interval == save_interval - 1:
            checkpoint = {
                "model": model.state_dict(),
                "k": model.spatial_encoding.subdivide_level.detach().cpu().to(
                    torch.uint8
                ),
            }
            torch.save(checkpoint, out_dir + "/" + config["model_name"])

        if config.get("use_adaptive_rhs", False) and step > subdivide_end and step % rhs_update_interval == rhs_update_interval - 1:
            M = M * 2
            batch_size = batch_size // 2
            indices = dr.arange(mi.UInt, 0, batch_size)
            indices = dr.repeat(indices, M)

        if step > subdivide_end and step % lr_update_interval == lr_update_interval - 1:
            current_lr = current_lr * 0.33
            optimizer = torch.optim.Adam(model.parameters(), lr=current_lr)

        if profiler is not None:
            profiler.finish_step()

    writer.close()
    if profiler is not None:
        profiler.report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neural Radiosity")
    parser.add_argument("-c", type=str, required=True)
    parser.add_argument("-m", type=str, default="")
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="Run only this many steps with synchronized stage timings.",
    )
    parser.add_argument(
        "--jit-fusion-encoding",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable tiny-cuda-nn JIT fusion for the encoding.",
    )

    args = parser.parse_args()
    config = json.load(open(args.c, "r"))
    if args.jit_fusion_encoding is not None:
        config.setdefault("model", {})["jit_fusion_encoding"] = (
            args.jit_fusion_encoding
        )

    out_dir = "result/" + config["output"]
    os.makedirs(out_dir, exist_ok=True)

    # prepare scene

    scene = mi.load_file(config["scene"], optimize=False)
    dscene = DynamicScene(scene)

    # prepare model
    model = get_model(config["model"]["type"], args.m, dscene, config["model"])

    # training parameters

    train(
        dscene,
        model,
        config["train"],
        out_dir,
        profile_steps=args.profile_steps,
    )
