# Neural Path Guiding

This directory contains a static-scene path-guiding demo based on
`model.npmixtures.NPMixtures`. The network predicts a mixture of
von Mises-Fisher (vMF) distributions at each shading point. During the
training frames, the renderer uses a mixture of BSDF and vMF sampling,
trains the guide online, and then freezes the network for the render-only
frames.

The current demo disables next-event estimation and Russian roulette. Delta
and null events always use BSDF sampling.

## Usage

```bash
python path_guiding/train.py [-c config.json] [--m model] [--path]
```

Arguments:

- `-c config.json`: path to the path-guiding configuration. If omitted,
  `path_guiding/config.json` is used.
- `--m model`: optional path to an existing path-guiding checkpoint.
- `--path`: render the pure BSDF path-tracing reference without guiding,
  NEE, or Russian roulette. This mode skips training and renders only
  `render_frames`.

## Configuration

```json
{
    "scene": "scenes/veach-ajar/scene.xml",
    "output": "veach-ajar-path-guiding",
    "train": {
        "train_frames": 128,
        "render_frames": 128,
        "spp_per_frame": 1,
        "max_depth": 6,
        "guide_fraction": 0.5,
        "guide_warmup_frames": 0,
        "training_batch_size": 262144,
        "learning_rate": 0.001,
        "max_importance_weight": null,
        "seed": 7,
        "image_name": "path_guided.exr",
        "model_name": "path_guiding.pth"
    },
    "model": {
        "encoding_type": "hash_grid",
        "feature_dim": 2,
        "n_levels": 8,
        "base_resolution": 16,
        "per_level_scale": 2.0,
        "log2_hashmap_size": 19,
        "n_mixtures": 8,
        "n_hidden_layers": 4,
        "n_neurons": 128
    }
}
```

The current path-guiding example uses a hash-grid encoding only. Vertex
features require a pre-refined mesh/model: either load a model whose mesh has
already been subdivided, or provide the pre-subdivided model when constructing
the vertex-feature encoding. The path-guiding demo does not currently perform
that mesh refinement automatically.
