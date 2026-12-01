import torch
import mitsuba as mi
import drjit as dr
import torch.nn as nn
import tinycudann as tcnn
import numpy as np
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
    def __init__(self, dscene, config: dict):
        super().__init__()

        self.bb_min = dscene.scene.bbox().min.torch().cuda()
        self.bb_max = dscene.scene.bbox().max.torch().cuda()

        self.n_mixtures = config["n_mixtures"]
        self.n_hidden_layers = config["n_hidden_layers"]
        self.n_neurons = config["n_neurons"]

        if self.encoding_type == "hash_grid":
            self.spatial_encoding = HashGrid(
                input_dim=3,
                num_levels=config["n_levels"],
                level_dim=config["feature_dim"],
                per_level_scale=config["per_level_scale"],
                base_resolution=config["base_resolution"],
                log2_hashmap_size=config["log2_hashmap_size"]
            )
            self.encoding_dim = self.spatial_encoding.output_dim
        elif self.encoding_type == "vertex":
            self.spatial_encoding = VertexFeature(
                dscene.scene,
                config["feature_dim"]
            )
            self.encoding_dim = config["feature_dim"]

        # encoding
        self.encoding = tcnn.Encoding(3 + 3 + 3, encoding_config)
        
        # mlp
        self.n_input_dims = self.feature_dim + self.encoding.n_output_dims
        layers = []
        for i in range(self.n_hidden_layers):
            layers.append(nn.Linear(self.n_neurons, self.n_neurons))
            layers.append(nn.ReLU())
        self.mlp = nn.Sequential(
            nn.Linear(self.n_input_dims, self.n_neurons),
            nn.ReLU(),
            *layers,
            nn.Linear(self.n_neurons, self.n_output_dims)
        )

    def forward(
        self,
        si,
        vars: np.ndarray,
        buv,
        face_idx=None,
        profiler=None,
        pack_rhs_inputs=False,
    ):

        with dr.suspend_grad():
            pos, dirs, normals, albedo = extract_input(si)

            count = dr.width(si.p)
            wi = vector3_to_torch(dirs, count)
            n = vector3_to_torch(normals, count)
            f_d = vector3_to_torch(albedo, count)

            wi[wi.isnan()] = 0.0
            n[n.isnan()] = 0.0
            
            wi = (nn.functional.normalize(wi, dim=1) + 1) * 0.5
            n = (nn.functional.normalize(n, dim=1) + 1) * 0.5

        if self.encoding_type == "hash_grid":
            pos = vector3_to_torch(
                (pos - self.bb_min) / (self.bb_max - self.bb_min), count)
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
        kappa = torch.exp(kappa)
        theta = torch.sigmoid(theta)
        phi = torch.sigmoid(phi)

        return weight, kappa, theta, phi
