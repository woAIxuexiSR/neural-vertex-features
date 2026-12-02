import argparse
import json
import os
import sys
from pathlib import Path

import torch
import drjit as dr
import mitsuba as mi
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.npmixtures import NPMixtures
from path_guiding.config import PathGuidingConfig
from path_guiding.integrator import (
    NoNEEPathIntegrator,
    PathGuidingIntegrator,
)

mi.set_variant(os.environ.get("MITSUBA_VARIANT", "cuda_rgb"))


def _load_checkpoint(model, path):
    if not path:
        return
    checkpoint = torch.load(path, map_location="cuda")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]
    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Path-guiding checkpoint must be a state dict or contain 'model'")
    model.load_state_dict(checkpoint)


def _save_checkpoint(model, optimizer, path, config):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
        },
        output,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Online neural path guiding: train for k frames, then "
            "render for t frames using 1/2 BSDF + 1/2 vMF MIS."
        )
    )
    parser.add_argument(
        "-c",
        default=str(Path(__file__).with_name("config.json")),
        help="Path-guiding JSON config",
    )
    parser.add_argument(
        "-m",
        "--m",
        default="",
        help="Optional guide checkpoint",
    )
    parser.add_argument(
        "--path",
        action="store_true",
        help=(
            "Render the pure BSDF path-tracing baseline without NEE, "
            "guiding, or Russian roulette. Only render_frames are used."
        ),
    )
    args = parser.parse_args()

    with open(args.c, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    train_config = config["train"]
    model_config = config["model"]

    guiding = PathGuidingConfig(
        train_frames=train_config["train_frames"],
        render_frames=train_config["render_frames"],
        spp_per_frame=train_config.get("spp_per_frame", 1),
        max_depth=train_config.get("max_depth", 10),
        guide_fraction=train_config.get("guide_fraction", 0.5),
        guide_warmup_frames=train_config.get(
            "guide_warmup_frames", 0),
        training_batch_size=train_config.get(
            "training_batch_size", 262144),
        learning_rate=train_config.get("learning_rate", 0.005),
        max_importance_weight=train_config.get(
            "max_importance_weight"),
    )

    scene = mi.load_file(config["scene"], optimize=False)

    output_dir = Path("result") / config.get(
        "output", "path-guiding")
    seed = train_config.get("seed", 7)

    if args.path:
        if guiding.render_frames == 0:
            raise ValueError(
                "--path requires train.render_frames to be positive")

        output_path = output_dir / train_config.get(
            "path_image_name", "path.exr")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        integrator = NoNEEPathIntegrator(
            max_depth=guiding.max_depth,
        )
        rendered_sum = None

        print(
            f"Pure PT baseline: {guiding.render_frames} frames, "
            f"spp={guiding.spp_per_frame}, max_depth={guiding.max_depth}, "
            "NEE=off, guiding=off, RR=off",
            flush=True,
        )

        progress = tqdm(
            range(guiding.render_frames),
            desc="Pure PT",
            unit="frame",
            dynamic_ncols=True,
        )
        for frame in progress:
            image = mi.render(
                scene,
                integrator=integrator,
                spp=guiding.spp_per_frame,
                # Match the seeds used by the render-only phase of the
                # guided run, which begins after train_frames.
                seed=seed + guiding.train_frames + frame,
            )
            rendered_sum = image if rendered_sum is None else (
                rendered_sum + image)
            dr.eval(rendered_sum)
            dr.flush_malloc_cache()

        mi.Bitmap(
            rendered_sum / guiding.render_frames
        ).write(str(output_path))
        print(f"Wrote {output_path}", flush=True)
        return

    model = NPMixtures(scene, model_config).cuda()
    _load_checkpoint(model, args.m)

    integrator = PathGuidingIntegrator(
        model,
        max_depth=guiding.max_depth,
        guide_fraction=guiding.guide_fraction,
        max_importance_weight=guiding.max_importance_weight,
        training_batch_size=guiding.training_batch_size,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=guiding.learning_rate,
    )

    output_path = output_dir / train_config.get(
        "image_name", "path_guided.exr")
    model_output = output_dir / train_config.get(
        "model_name", "path_guiding.pth")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rendered_sum = None
    rendered_frames = 0
    print(
        f"Path guiding: {guiding.train_frames} training frames + "
        f"{guiding.render_frames} render frames, "
        f"alpha={guiding.guide_fraction:.3f}, NEE=off",
        flush=True,
    )

    progress = tqdm(
        range(guiding.total_frames),
        desc="Path guiding",
        unit="frame",
        dynamic_ncols=True,
    )
    for frame in progress:
        training = guiding.is_training_frame(frame)
        fraction = guiding.guiding_fraction(frame)
        integrator.begin_frame(
            training=training,
            guide_fraction=fraction,
        )

        image = mi.render(
            scene,
            integrator=integrator,
            spp=guiding.spp_per_frame,
            seed=seed + frame,
        )
        dr.flush_malloc_cache()

        if training:
            # The current integrator consumes its frame records on one
            # optimizer update. Keep one update per frame for now.
            loss = integrator.optimize(optimizer)
            if loss is not None:
                progress.set_postfix(loss=f"{loss:.6g}")
        else:
            rendered_sum = image if rendered_sum is None else (
                rendered_sum + image)
            dr.eval(rendered_sum)
            rendered_frames += 1

    if rendered_frames:
        # Save the guide before writing the image so a filesystem/API error
        # during image export does not discard the completed training run.
        _save_checkpoint(model, optimizer, model_output, config)
        # Mitsuba's Bitmap.write() expects its filesystem path type (or a
        # string); pathlib.Path is not accepted by the current Python API.
        mi.Bitmap(rendered_sum / rendered_frames).write(str(output_path))
        print(f"Wrote {output_path}", flush=True)
        print(f"Wrote {model_output}", flush=True)
    else:
        _save_checkpoint(model, optimizer, model_output, config)
        print(
            "No render-only frames were requested; saved the guide checkpoint "
            f"to {model_output}",
            flush=True,
        )


if __name__ == "__main__":
    main()
