import torch

from .vmf import VMFMixture


def forward_kl_loss(
    mixture: VMFMixture,
    direction: torch.Tensor,
    target_value: torch.Tensor,
    proposal_pdf: torch.Tensor,
    max_importance_weight: float | None = None,
):
    """Monte Carlo gradient estimator for KL(target || mixture).

    target_value is an unnormalized scalar target such as luminance(L_i)
    or luminance(f_s * L_i * abs(cos(theta))). proposal_pdf is the actual
    behavior PDF used to generate direction, including the BSDF/guiding
    selection probabilities.
    """
    if target_value.shape != (mixture.weights.shape[0],):
        raise ValueError("target_value must have shape [N]")
    if proposal_pdf.shape != target_value.shape:
        raise ValueError("proposal_pdf must have shape [N]")

    importance = (
        target_value.detach().clamp_min(0.0)
        / proposal_pdf.detach().clamp_min(1e-12)
    )
    if max_importance_weight is not None:
        importance = importance.clamp_max(max_importance_weight)

    return torch.mean(
        -importance * mixture.log_prob(direction))
