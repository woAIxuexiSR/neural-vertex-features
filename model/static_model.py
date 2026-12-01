import torch
import mitsuba as mi
import drjit as dr
import torch.nn as nn
import tinycudann as tcnn
import numpy as np
import os
from contextlib import nullcontext

from encoding.vertex_feature import VertexFeature
from integrators.lhs_rhs import extract_input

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

class StaticModel(nn.Module):
    def __init__(self, dscene, config: dict):
        super().__init__()

        self.bb_min = dscene.scene.bbox().min
        self.bb_max = dscene.scene.bbox().max

        self.spatial_encoding = VertexFeature(
            dscene.scene,
            config["feature_dim"],
            params=dscene.params,
            max_subdivide_level=config.get("max_subdivide_level", 5),
            max_virtual_ratio=config.get("max_virtual_ratio", 0.5),
        )
        self.encoding_dim = config["feature_dim"]

        # encoding
        self.encoding = tcnn.Encoding(3 + 3 + 3, encoding_config)
        self.jit_fusion_requested = bool(
            config.get("jit_fusion_encoding", True)
        )
        self.jit_fusion_supported = False
        if self.jit_fusion_requested:
            supports_jit_fusion = getattr(tcnn, "supports_jit_fusion", None)
            if supports_jit_fusion is not None:
                self.jit_fusion_supported = bool(supports_jit_fusion())
            if self.jit_fusion_supported:
                self.encoding.jit_fusion = True
        print(
            "tiny-cuda-nn encoding JIT fusion: "
            f"requested={self.jit_fusion_requested}, "
            f"supported={self.jit_fusion_supported}, "
            f"enabled={self.jit_fusion_supported}",
            flush=True,
        )
        
        # Use the same fused MLP backend as the dynamic model.
        self.n_hidden_layers = config["n_hidden_layers"]
        self.n_neurons = config["n_neurons"]

        self.n_input_dims = self.encoding_dim + self.encoding.n_output_dims
        mlp_config = {
            **network_config,
            "n_neurons": self.n_neurons,
            "n_hidden_layers": self.n_hidden_layers,
        }
        self.mlp = tcnn.Network(self.n_input_dims, 3, mlp_config)

    def forward(
        self,
        si,
        vars: np.ndarray,
        buv,
        face_idx=None,
        profiler=None,
    ):
        timer = (
            profiler.measure
            if profiler is not None
            else lambda _: nullcontext()
        )

        with timer("model.drjit_to_torch"):
            with dr.suspend_grad():
                _, dirs, normals, albedo = extract_input(si)

                count = dr.width(si.p)
                packed = dr.stack(
                    [
                        dirs.x,
                        dirs.y,
                        dirs.z,
                        normals.x,
                        normals.y,
                        normals.z,
                        albedo.x,
                        albedo.y,
                        albedo.z,
                    ],
                    axis=0,
                ).torch()
                wi, n, f_d = (
                    packed.reshape(3, 3, count)
                    .transpose(1, 2)
                    .unbind(0)
                )

                wi[wi.isnan()] = 0.0
                n[n.isnan()] = 0.0

                wi = (nn.functional.normalize(wi, dim=1) + 1) * 0.5
                n = (nn.functional.normalize(n, dim=1) + 1) * 0.5

        with timer("model.vertex_features"):
            x = self.spatial_encoding(
                si,
                buv,
                face_idx=face_idx,
                profiler=profiler,
            )
        with timer("model.encoding"):
            e = self.encoding(
                torch.cat([wi, n, f_d], dim=1)
            ).to(torch.float32)
            x = torch.cat([x, e], dim=1)
        with timer("model.mlp"):
            output = self.mlp(x).to(torch.float32).abs() * f_d

        return output
