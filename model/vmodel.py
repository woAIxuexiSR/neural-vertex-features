import torch
import mitsuba as mi
import drjit as dr
import torch.nn as nn
import tinycudann as tcnn
import numpy as np
import os

from encoding.frequency import Frequency
from encoding.dense_grid import DenseGrid
from encoding.hash_grid import HashGrid, TCNNGrid
from encoding.compact_hash import CompactHash
from encoding.vertex_feature import VertexFeature
from encoding.kplanes import KPlanes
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
    "otype": "CutlassMLP",
    # "otype": "FullyFusedMLP",
    "activation": "ReLU",
    "output_activation": "None",
    "n_neurons": 128,
    "n_hidden_layers": 4,
}

class VModel(nn.Module):
    def __init__(self, dscene, config: dict):
        super().__init__()

        self.bb_min = dscene.scene.bbox().min
        self.bb_max = dscene.scene.bbox().max

        self.spatial_encoding = VertexFeature(dscene.scene, config["feature_dim"])
        self.encoding_dim = config["feature_dim"]

        # encoding
        self.encoding = tcnn.Encoding(3 + 3 + 3, encoding_config)
        
        # mlp
        self.n_hidden_layers = config["n_hidden_layers"]
        self.n_neurons = config["n_neurons"]

        self.n_input_dims = self.encoding_dim + self.encoding.n_output_dims
        layers = []
        for _ in range(self.n_hidden_layers):
            layers.append(nn.Linear(self.n_neurons, self.n_neurons))
            layers.append(nn.ReLU())
        self.mlp = nn.Sequential(
            nn.Linear(self.n_input_dims, self.n_neurons),
            nn.ReLU(),
            *layers,
            nn.Linear(self.n_neurons, 3)
        )
        # network_config["n_neurons"] = self.n_neurons
        # network_config["n_hidden_layers"] = self.n_hidden_layers
        # self.mlp = tcnn.Network(self.n_input_dims, 3, network_config)

    def forward(self, si, vars: np.ndarray, buv):

        with dr.suspend_grad():
            _, dirs, normals, albedo = extract_input(si)

            count = dr.width(si.p)
            wi = vector3_to_torch(dirs, count)
            n = vector3_to_torch(normals, count)
            f_d = vector3_to_torch(albedo, count)

            wi[wi.isnan()] = 0.0
            n[n.isnan()] = 0.0
            
            wi = (nn.functional.normalize(wi, dim=1) + 1) * 0.5
            n = (nn.functional.normalize(n, dim=1) + 1) * 0.5
        
        x = self.spatial_encoding(si, buv)
        e = self.encoding(torch.cat([wi, n, f_d], dim=1)).to(torch.float32)
        x = torch.cat([x, e], dim=1)

        return self.mlp(x).to(torch.float32).abs() * f_d
