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
        pack_rhs_inputs=False,
    ):
        # Keep the profiler argument for the shared model interface. Detailed
        # model timings are intentionally omitted; the training loop measures
        # the larger render stages.
        timer = lambda _: nullcontext()

        with timer("model.drjit_to_torch"):
            with dr.suspend_grad():
                _, dirs, normals, albedo = extract_input(si)

                count = dr.width(si.p)
                channels = [
                    dirs.x,
                    dirs.y,
                    dirs.z,
                    normals.x,
                    normals.y,
                    normals.z,
                    albedo.x,
                    albedo.y,
                    albedo.z,
                ]
                if pack_rhs_inputs:
                    shape_idx = dr.reinterpret_array(
                        mi.Int,
                        dr.reinterpret_array(mi.UInt, si.shape),
                    )
                    prim_idx = dr.reinterpret_array(mi.Int, si.prim_index)
                    valid = si.is_valid()
                    channels.extend([
                        buv.x,
                        buv.y,
                        mi.Float(shape_idx),
                        mi.Float(prim_idx),
                        dr.select(valid, mi.Float(1.0), mi.Float(0.0)),
                    ])
                packed = dr.stack(channels, axis=0).torch()
                packed = packed.reshape(len(channels), count).transpose(0, 1)
                wi = packed[:, 0:3]
                n = packed[:, 3:6]
                f_d = packed[:, 6:9]
                buv_torch = packed[:, 9:11] if pack_rhs_inputs else None
                if pack_rhs_inputs:
                    shape_idx_torch = packed[:, 11].to(torch.int64)
                    prim_idx_torch = packed[:, 12].to(torch.int64)
                    valid_torch = packed[:, 13] > 0.5
                    rhs_face_idx = self.spatial_encoding.face_idx_from_intersection(
                        shape_idx_torch,
                        prim_idx_torch,
                        valid_torch,
                    )
                else:
                    rhs_face_idx = face_idx

                wi[wi.isnan()] = 0.0
                n[n.isnan()] = 0.0

                wi = (nn.functional.normalize(wi, dim=1) + 1) * 0.5
                n = (nn.functional.normalize(n, dim=1) + 1) * 0.5

        with timer("model.vertex_features"):
            x = self.spatial_encoding(
                si,
                buv_torch if buv_torch is not None else buv,
                face_idx=rhs_face_idx,
                valid_mask=valid_torch if pack_rhs_inputs else None,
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
