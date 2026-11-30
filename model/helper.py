from model.loss import *
import torch

from model.static_model import StaticModel
from model.dynamic_model import DynamicModel

def get_loss_fn(name):

    if name == "l2":
        return l2_loss
    elif name == "weighted_l2_loss":
        return weighted_l2_loss
    elif name == "normed_l2":
        return normed_l2_loss
    elif name =="normed_semi_l2":
        return normed_semi_l2_loss
    elif name == "weighted_normed_semi_l2":
        return weighted_normed_semi_l2_loss
    elif name == "l1":
        return l1_loss
    elif name == "normed_l1":
        return normed_l1_loss
    elif name == "normed_semi_l1":
        return normed_semi_l1_loss
    elif name == "cross_l1":
        return cross_l1_loss
    elif name == "normed_cross_l1":
        return normed_cross_l1_loss
    elif name == "cross_l2":
        return cross_l2_loss
    elif name == "normed_cross_l2":
        return normed_cross_l2_loss
    else:
        raise ValueError(f"Unknown loss function: {name}")
    
def get_model(name, path, *args):

    if name == "StaticModel":
        model = StaticModel(*args)
    elif name == "DynamicModel":
        model = DynamicModel(*args)
    else:
        raise ValueError(f"Unknown model type: {name}")

    model = model.cuda()
    if path != "":
        checkpoint = torch.load(path)
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            if checkpoint.get("format_version") != 2:
                raise RuntimeError(
                    "This checkpoint uses the legacy non-hierarchical "
                    "vertex-feature format and cannot be loaded."
                )
            model.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint)
        model.spatial_encoding.refresh_runtime_state()

    return model
