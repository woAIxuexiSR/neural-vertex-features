import torch
import drjit as dr
import mitsuba as mi
import torch.nn as nn
import tinycudann as tcnn
import numpy as np
import os
from contextlib import nullcontext
from encoding.vertex_feature import VertexFeature
from integrators.lhs_rhs import extract_input

mi.set_variant(os.environ.get("MITSUBA_VARIANT", "cuda_rgb"))
grid_config = {
    "otype": "HashGrid",
    "n_dims_to_encode": 3,
    "n_levels": 8,
    "n_features_per_level": 8,
    "log2_hashmap_size": 19,
    "base_resolution": 32,
    "per_level_scale": 2.0,
    "interpolation": "Linear",
}

direction_normal_config = {
    "otype": "SphericalHarmonics",
    "n_dims_to_encode": 3,
    "degree": 4,
}

# direction_normal_config = {
#     "otype": "OneBlob",
#     "n_dims_to_encode": 3,
#     "n_bins": 8,
# }

reflectance_config = {
    "otype": "Identity",
    "n_dims_to_encode": 3,
}

roughness_config = {
    "otype": "OneBlob",
    "n_dims_to_encode": 1,
    "n_bins": 8 
}

network_config = {
    "otype": "CutlassMLP",
    # "otype": "FullyFusedMLP",
    "activation": "ReLU",
    "output_activation": "None",
    "n_neurons": 128,
    "n_hidden_layers": 4,
}

vvmlp_encoding_config = {
	"otype": "Frequency",
    "n_dims_to_encode": 1,
	"n_frequencies": 8,
}

vvmlp_network_config = {
    # "otype": "CutlassMLP",
    "otype": "FullyFusedMLP",
    "activation": "ReLU",
    "output_activation": "None",
    "n_neurons": 128,
    "n_hidden_layers": 4,
}

class DynamicModel(nn.Module):

    def __init__(self, dscene, config: dict):
        super().__init__()
        self.bb_min = dscene.scene.bbox().min
        self.bb_max = dscene.scene.bbox().max
        self.var_num = dscene.var_num

        self.spatial_encoding = VertexFeature(
            dscene.scene,
            config["feature_dim"],
            params=dscene.params,
            max_subdivide_level=config.get("max_subdivide_level", 5),
            max_virtual_ratio=config.get("max_virtual_ratio", 0.5),
        )
        self.encoding_dim = config["feature_dim"]

        encoding_config = {"otype": "Composite", "nested": []}

        var_config = {
            "otype": config["grid_type_2d"],
            "n_dims_to_encode": 2,
            "n_levels": config["n_levels_2d"],
            "n_features_per_level": config["n_features_per_level_2d"],
            "base_resolution": config["base_resolution_2d"],
            "per_level_scale": config["per_level_scale_2d"],
            "interpolation": "Linear",
        }

        # make an integrated encoding for all variables to define its reduce type
        var_encoding_config = {
            "otype": "Composite", 
            "reduction": "concatenation",
            "nested": []
        }
        for _ in range(self.var_num * 3):
            var_encoding_config["nested"].append(var_config)

        encoding_config["nested"].append(var_encoding_config)

        encoding_config["nested"].append(direction_normal_config)
        encoding_config["nested"].append(direction_normal_config)
        encoding_config["nested"].append(reflectance_config)

        network_config["n_neurons"] = config["n_neurons"]
        network_config["n_hidden_layers"] = config["n_hidden_layers"]

        self.n_input_dims = 3 * self.var_num * 2 + 3 + 3 + 3
        self.encoding = tcnn.Encoding(self.n_input_dims, encoding_config)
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

        self.vvmlp_output_dims = config.get("vvmlp_output_dims", 128)
        vvmlp_encoding_config["n_dims_to_encode"] = self.var_num
        self.vvmlp = tcnn.NetworkWithInputEncoding(self.var_num, self.vvmlp_output_dims, vvmlp_encoding_config, vvmlp_network_config)
        
        self.mlp_input_dims = self.encoding_dim + self.encoding.n_output_dims + self.vvmlp_output_dims
        self.mlp = tcnn.Network(self.mlp_input_dims, 3, network_config)
        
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
                pos, dirs, normals, albedo = extract_input(si)

                count = dr.width(si.p)
                pos = (pos - self.bb_min) / (self.bb_max - self.bb_min)
                channels = [
                    pos.x,
                    pos.y,
                    pos.z,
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
                pos = packed[:, 0:3]
                wi = packed[:, 3:6]
                n = packed[:, 6:9]
                f_d = packed[:, 9:12]
                buv_torch = packed[:, 12:14] if pack_rhs_inputs else None
                if pack_rhs_inputs:
                    shape_idx_torch = packed[:, 14].to(torch.int64)
                    prim_idx_torch = packed[:, 15].to(torch.int64)
                    valid_torch = packed[:, 16] > 0.5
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
            e = self.spatial_encoding(
                si,
                buv_torch if buv_torch is not None else buv,
                face_idx=rhs_face_idx,
                valid_mask=valid_torch if pack_rhs_inputs else None,
                profiler=profiler,
            )

        var_num = self.var_num
        with timer("model.encoding"):
            vars = torch.as_tensor(
                vars, device=pos.device, dtype=torch.float32)
            pos_per_var = pos[:, None, :].expand(-1, var_num, -1)
            var_per_pos = vars.view(1, var_num, 1).expand(
                pos.shape[0], -1, 3)
            x = torch.stack(
                (pos_per_var, var_per_pos), dim=-1
            ).reshape(pos.shape[0], var_num * 6)
            x = torch.cat([x, wi, n, f_d], dim=1).to(torch.float32)
            y = self.encoding(x)

        with timer("model.variable_mlp"):
            v = vars.view(1, var_num).expand(
                pos.shape[0], -1).contiguous()
            v2 = self.vvmlp(v)

        with timer("model.mlp"):
            y2 = self.mlp(
                torch.cat([e, y, v2], dim=1)
            ).to(torch.float32).abs()
        return y2 * f_d
