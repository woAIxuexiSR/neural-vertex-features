# Neural Path Guiding

This directory contains the path-guiding implementation built around
`model.npmixtures.NPMixtures`. The network predicts a mixture of von
Mises-Fisher (vMF) distributions at each shading point.

## Target

The first implementation should learn the full product integrand:

```text
D(x, wo, wi) = luminance(f_s(x, wo, wi) * L_i(x, wi) * |cos(theta_i)|)
```

The network is conditioned on position, outgoing direction, shading normal,
and material features. Its output is:

```text
weights: [N, K]
kappa:   [N, K]
theta:   [N, K]
phi:     [N, K]
```

`theta` and `phi` are normalized spherical coordinates. They are converted
to world-space unit mean directions before evaluating or sampling the vMF
mixture.

## Sampling

Guiding is only used at smooth, non-delta surface interactions. The
continuation direction is sampled from:

```text
q(wi) = alpha * p_guide(wi) + (1 - alpha) * p_bsdf(wi)
```

The initial implementation uses `alpha = 0.5`. Delta and null events always
use the BSDF sampler. Keeping a nonzero BSDF fraction is important for
support and robustness while the neural distribution is still inaccurate.

For a direction sampled by either technique, the continuation throughput is:

```text
throughput *= bsdf_value / q(wi)
```

Mitsuba's smooth `bsdf.eval_pdf()` value already follows the renderer's
BSDF-times-cosine convention. A direction sampled by the BSDF must therefore
be re-evaluated so its weight can use the combined PDF instead of the BSDF
PDF alone.

When next-event estimation is enabled, emitter-sampling MIS must also use
the combined continuation PDF `q`, not just `p_bsdf`. The previous-vertex
PDF stored for emitter-hit MIS is likewise `q`.

Mitsuba provides stable vMF primitives:

```python
mi.warp.square_to_von_mises_fisher(sample, kappa)
mi.warp.square_to_von_mises_fisher_pdf(direction, kappa)
```

The renderer integration should use these primitives after selecting a
mixture component. The Torch implementation in `vmf.py` is the training
counterpart and a reference for numerical validation.

## Online Training

Rendering is split into two phases:

1. `train_frames`: render, collect path records, and update the network.
2. `render_frames`: freeze the network and only render.

One optimizer update is performed after each training frame by default.
A replay buffer keeps recent samples so that the minibatch is not limited
to a single image-space sample pattern. Inference uses an exponential moving
average copy of the model once that support is added.

Each non-delta path vertex records:

```text
network inputs
sampled world-space wi
behavior PDF q(wi)
downstream incident radiance estimate L_i
BSDF value for product-integrand learning
```

The path is traced first. Suffix radiance is then propagated backward through
the stored vertices to form the training target. Sampling decisions and path
radiance are detached; gradients only flow through the predicted mixture PDF.

The forward-KL gradient estimator is implemented as weighted negative log
likelihood:

```text
loss = mean(-(D(wi) / q(wi)) * log(p_guide(wi)))
```

`D / q` is detached. Optional weight clipping can reduce fireflies but biases
the training gradient, so it is disabled by default.

## Integration Plan

### Phase 1: distribution and model

- Repair `NPMixtures` configuration and output dimensions.
- Validate vMF normalization, sampling, and PDF consistency.
- Start with `K = 8`, a three-layer decoder of width 64, and Adam.

### Phase 2: minimal guided path tracer

- Add a fixed-depth wavefront-style Python integrator.
- Disable NEE and Russian roulette for the first correctness comparison.
- Batch all active vertices at a depth into one network inference.
- Compare pure BSDF sampling with `alpha = 0` against Mitsuba path tracing.
- Enable vMF/BSDF sampling and verify unbiased convergence.

### Phase 3: online training

- Store per-depth path records.
- Back-propagate suffix radiance after path termination.
- Add the replay buffer and per-frame optimizer updates.
- Freeze the network after `train_frames`.

### Phase 4: production path features

- Add NEE with combined-PDF MIS.
- Add Russian roulette.
- Add EMA inference weights and checkpointing.
- Add profiling for ray tracing, network inference, vMF sampling, data
  collection, and optimizer time.

## Correctness Requirements

- Never apply guiding to delta events.
- Always divide by the exact behavior PDF that sampled the direction.
- Use the same world/local frame convention in sampling and PDF evaluation.
- Use the combined continuation PDF for emitter-hit and NEE MIS.
- Do not back-propagate through the sampled path or radiance estimate.
- A random untrained guide must remain unbiased, though it will be noisy.
- `alpha = 0` must reproduce the BSDF-only implementation.
