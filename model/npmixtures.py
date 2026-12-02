import torch
import mitsuba as mi
import drjit as dr
import torch.nn as nn
import tinycudann as tcnn
import os

from encoding.hash_grid import HashGrid
from encoding.vertex_feature import VertexFeature, point2_to_torch
from integrators.lhs_rhs import extract_input, vector3_to_torch

mi.set_variant(os.environ.get("MITSUBA_VARIANT", "cuda_rgb"))

encoding_config = {
    "otype": "Composite", 
    "reduction": "concatenation",
    "nested": [
        {
            "otype": "SphericalHarmonics",
            "n_dims_to_encode": 3,
            "degree": 4,
        },
        {
            "otype": "SphericalHarmonics",
            "n_dims_to_encode": 3,
            "degree": 4,
        },
        {
            "otype": "Identity",
            "n_dims_to_encode": 3,
        },
    ]
}

network_config = {
    "otype": "FullyFusedMLP",
    "activation": "ReLU",
    "output_activation": "None",
    "n_neurons": 128,
    "n_hidden_layers": 4,
}

class NPMixtures(nn.Module):
    """Static-scene vMF mixture predictor for path guiding."""

    def __init__(self, scene: mi.Scene, config: dict):
        super().__init__()

        self.bb_min = scene.bbox().min.torch().cuda()
        self.bb_max = scene.bbox().max.torch().cuda()

        self.encoding_type = config.get("encoding_type", "hash_grid")
        self.feature_dim = config.get("feature_dim", 2)
        self.n_mixtures = config.get("n_mixtures", 8)
        self.n_hidden_layers = config.get("n_hidden_layers", 4)
        self.n_neurons = config.get("n_neurons", 128)

        if self.encoding_type == "hash_grid":
            self.spatial_encoding = HashGrid(
                input_dim=3,
                num_levels=config.get("n_levels", 8),
                level_dim=self.feature_dim,
                per_level_scale=config.get("per_level_scale", 2.0),
                base_resolution=config.get("base_resolution", 16),
                log2_hashmap_size=config.get("log2_hashmap_size", 19),
            )
            self.encoding_dim = self.spatial_encoding.output_dim
        elif self.encoding_type == "vertex":
            params = mi.traverse(scene)
            self.spatial_encoding = VertexFeature(
                scene,
                self.feature_dim,
                params=params,
            )
            self.encoding_dim = self.feature_dim
        else:
            raise ValueError(
                f"Unknown path-guiding encoding: {self.encoding_type}")

        # encoding
        self.encoding = tcnn.Encoding(9, encoding_config)

        # The network predicts four parameters per vMF lobe:
        # mixture logit, concentration, normalized polar angle, and azimuth.
        self.n_output_dims = 4 * self.n_mixtures
        self.n_input_dims = (
            self.encoding_dim
            + self.encoding.n_output_dims
        )
        mlp_config = {
            **network_config,
            "n_neurons": self.n_neurons,
            "n_hidden_layers": self.n_hidden_layers,
        }
        self.mlp = tcnn.Network(
            self.n_input_dims,
            self.n_output_dims,
            mlp_config,
        )

    def forward(
        self,
        si,
        buv,
        face_idx=None,
        profiler=None,
        pack_rhs_inputs=False,
    ):

        with dr.suspend_grad():
            pos, dirs, normals, albedo = extract_input(si)

            count = dr.width(si.p)
            pos = vector3_to_torch(pos, count)
            wi = vector3_to_torch(dirs, count)
            n = vector3_to_torch(normals, count)
            f_d = vector3_to_torch(albedo, count)

            pos = (pos - self.bb_min) / (self.bb_max - self.bb_min)
            pos = torch.nan_to_num(pos, nan=0.0, posinf=1.0, neginf=0.0)
            pos.clamp_(0.0, 1.0)
            wi[wi.isnan()] = 0.0
            n[n.isnan()] = 0.0
            
            wi = (nn.functional.normalize(wi, dim=1) + 1) * 0.5
            n = (nn.functional.normalize(n, dim=1) + 1) * 0.5

        if self.encoding_type == "hash_grid":
            x = self.spatial_encoding(pos)
        elif self.encoding_type == "vertex":
            x = self.spatial_encoding(
                si,
                point2_to_torch(buv, dr.width(si.p))
                if pack_rhs_inputs else buv,
                face_idx=face_idx,
                profiler=profiler,
            )

        e = self.encoding(torch.cat([wi, n, f_d], dim=1)).to(torch.float32)
        x = torch.cat([x, e], dim=1)
        x = self.mlp(x)

        weight, kappa, theta, phi = torch.split(x, self.n_mixtures, dim=1)
        weight = torch.softmax(weight, dim=1)
        kappa = torch.nn.functional.softplus(kappa).clamp_max(1e4)
        theta = torch.sigmoid(theta)
        phi = torch.sigmoid(phi)

        return weight, kappa, theta, phi
