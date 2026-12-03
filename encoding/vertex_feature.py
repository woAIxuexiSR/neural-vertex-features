import torch
import mitsuba as mi
import drjit as dr
import torch.nn as nn
import numpy as np
import os
from contextlib import nullcontext
from dataclasses import dataclass

from dscene.sample import valid_shape

mi.set_variant(os.environ.get("MITSUBA_VARIANT", "cuda_rgb"))


def point2_to_torch(value, expected_count=None):
    value = value.torch() if hasattr(value, "torch") else value
    if (
        value.ndim == 2
        and value.shape[0] == 2
        and (expected_count is None or value.shape[1] == expected_count)
    ):
        value = value.transpose(0, 1)
    if value.ndim != 2 or value.shape[1] != 2:
        raise ValueError(
            f"Expected Point2f samples with shape [N, 2], got {tuple(value.shape)}"
        )
    return value.contiguous()


def mitsuba_array_from_torch(array_type, value, channel_count):
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.ndim != 2 or value.shape[1] != channel_count:
        raise ValueError(
            f"Expected Torch samples with shape [N, {channel_count}], "
            f"got {tuple(value.shape)}"
        )
    value = value.to(dtype=torch.float32)
    return array_type(
        *(mi.Float(value[:, i].contiguous()) for i in range(channel_count))
    )


@dataclass(frozen=True)
class MeshRecord:
    shape_id: str
    position_key: str
    normal_key: str | None
    texcoord_key: str | None
    position_start: int
    position_count: int
    normal_start: int
    normal_count: int
    texcoord_start: int
    texcoord_count: int
    face_start: int
    face_count: int

    @property
    def position_slice(self):
        return slice(
            self.position_start,
            self.position_start + self.position_count,
        )

    @property
    def normal_slice(self):
        return slice(
            self.normal_start,
            self.normal_start + self.normal_count,
        )

    @property
    def face_slice(self):
        return slice(self.face_start, self.face_start + self.face_count)


@dataclass
class MeshData:
    records: list[MeshRecord]
    idx_map: torch.Tensor
    vertices: torch.Tensor
    faces: torch.Tensor
    faces_ref: torch.Tensor
    face_vertices: torch.Tensor
    normals: torch.Tensor
    face_normals: torch.Tensor
    texcoords: torch.Tensor
    face_texcoords: torch.Tensor
    voffsets: torch.Tensor
    foffsets: torch.Tensor


def parameter_tensor(params, key, channels, dtype):
    value = params[key]
    tensor = value.torch() if hasattr(value, "torch") else torch.as_tensor(value)
    if tensor.numel() == 0:
        return tensor.to(dtype=dtype).reshape(0, channels)
    if tensor.ndim != 2 or tensor.shape[1] != channels:
        tensor = tensor.reshape(-1, channels)
    return tensor.to(dtype=dtype).contiguous()


def parameter_index(params, key):
    value = params[key]
    tensor = value.torch() if hasattr(value, "torch") else torch.as_tensor(value)
    return tensor.reshape(-1).to(dtype=torch.int64).contiguous()


def indexed_faces(
    params,
    key,
    packed_faces,
    value_count,
    fallback_faces=None,
):
    if packed_faces.numel() == 0:
        return packed_faces.to(torch.int64)

    if key in params.keys():
        index = parameter_index(params, key)
        if index.numel() > 0:
            max_corner = int(packed_faces.max().item())
            if index.shape[0] <= max_corner:
                raise RuntimeError(
                    f"{key}: index table has {index.shape[0]} entries, "
                    f"but faces reference packed vertex {max_corner}"
                )
            resolved = index[packed_faces.to(torch.int64)]
            if int(resolved.min().item()) < 0 or int(
                resolved.max().item()
            ) >= value_count:
                raise RuntimeError(
                    f"{key}: resolved indices fall outside "
                    f"[0, {value_count})"
                )
            return resolved

    max_corner = int(packed_faces.max().item())
    if max_corner < value_count:
        return packed_faces.to(torch.int64)
    if fallback_faces is not None:
        fallback_faces = fallback_faces.to(torch.int64)
        if int(fallback_faces.min().item()) >= 0 and int(
            fallback_faces.max().item()
        ) < value_count:
            return fallback_faces
    raise RuntimeError(
        f"{key}: {value_count} values cannot cover packed vertex "
        f"index {max_corner}"
    )


def extract_mesh_data(scene: mi.Scene, params: mi.SceneParameters):
    if mi.variant().startswith("scalar"):
        shape_ptrs = scene.shapes()
        shape_indices = list(range(len(shape_ptrs)))
    else:
        shape_ptrs = scene.shapes_dr()
        shape_idx = dr.reinterpret_array(
            mi.Int, dr.reinterpret_array(mi.UInt, shape_ptrs))
        shape_indices = (
            shape_idx.torch()
            .reshape(-1)
            .to(device="cpu", dtype=torch.int64)
            .tolist()
        )
    shape_ids = [
        (shape_ptr.id(), shape_ptr, shape_indices[i])
        for i, shape_ptr in enumerate(shape_ptrs)
    ]
    parameter_keys = set(params.keys())

    num_shapes = len(scene.shapes())
    idx_map = torch.zeros(
        max(num_shapes + 1, max(shape_indices, default=0) + 1),
        dtype=torch.int32,
    )
    for i, index in enumerate(shape_indices):
        idx_map[index] = i

    vertices, faces, faces_ref, face_vertices = [], [], [], []
    normals, face_normals = [], []
    texcoords, face_texcoords = [], []
    records = []
    index_count = idx_map.shape[0]
    voffsets = np.zeros(index_count, dtype=np.int32)
    foffsets = np.zeros(index_count, dtype=np.int32)
    voffset, noffset, toffset, foffset = 0, 0, 0, 0
    for shape_id, shape_ptr, idx in sorted(shape_ids, key=lambda x: x[0]):
        if valid_shape(shape_ptr):
            shape_name = str(shape_id)
            position_key = shape_name + ".positions"
            face_key = shape_name + ".faces"
            shape_vertices = parameter_tensor(
                params, position_key, 3, torch.float32)
            shape_faces = parameter_tensor(
                params, face_key, 3, torch.int32)
            shape_position_faces = indexed_faces(
                params,
                shape_name + ".position_index",
                shape_faces,
                shape_vertices.shape[0],
            )
            shape_faces_ref = torch.full(
                (shape_faces.shape[0],),
                idx,
                dtype=torch.int32,
                device=shape_faces.device,
            )
            normals_key = shape_name + ".normals"
            if normals_key in parameter_keys:
                shape_normals = parameter_tensor(
                    params, normals_key, 3, torch.float32)
            else:
                normals_key = None
                shape_normals = shape_vertices.new_zeros(
                    (shape_vertices.shape[0], 3))
            if shape_normals.shape[0] == 0:
                normals_key = None
                shape_normals = shape_vertices.new_zeros(
                    (shape_vertices.shape[0], 3))
            if normals_key is None:
                shape_normal_faces = shape_position_faces
            else:
                shape_normal_faces = indexed_faces(
                    params,
                    shape_name + ".normal_index",
                    shape_faces,
                    shape_normals.shape[0],
                    fallback_faces=shape_position_faces,
                )

            texcoords_key = shape_name + ".texcoords"
            if texcoords_key in parameter_keys:
                shape_texcoords = parameter_tensor(
                    params, texcoords_key, 2, torch.float32)
            else:
                texcoords_key = None
                shape_texcoords = shape_vertices.new_zeros(
                    (shape_vertices.shape[0], 2))
            if shape_texcoords.shape[0] == 0:
                texcoords_key = None
                shape_texcoords = shape_vertices.new_zeros(
                    (shape_vertices.shape[0], 2))
            if texcoords_key is None:
                shape_texcoord_faces = shape_position_faces
            else:
                shape_texcoord_faces = indexed_faces(
                    params,
                    shape_name + ".texcoord_index",
                    shape_faces,
                    shape_texcoords.shape[0],
                    fallback_faces=shape_position_faces,
                )

            vertices.append(shape_vertices)
            faces.append(shape_position_faces.to(torch.int32))
            faces_ref.append(shape_faces_ref)
            face_vertices.append(
                (shape_position_faces + voffset).to(torch.int32))
            normals.append(shape_normals)
            face_normals.append(
                (shape_normal_faces + noffset).to(torch.int32))
            texcoords.append(shape_texcoords)
            face_texcoords.append(
                (shape_texcoord_faces + toffset).to(torch.int32))
            records.append(MeshRecord(
                shape_id=shape_name,
                position_key=position_key,
                normal_key=normals_key,
                texcoord_key=texcoords_key,
                position_start=voffset,
                position_count=shape_vertices.shape[0],
                normal_start=noffset,
                normal_count=shape_normals.shape[0],
                texcoord_start=toffset,
                texcoord_count=shape_texcoords.shape[0],
                face_start=foffset,
                face_count=shape_faces.shape[0],
            ))

            voffsets[idx] = voffset
            foffsets[idx] = foffset
            voffset += shape_vertices.shape[0]
            noffset += shape_normals.shape[0]
            toffset += shape_texcoords.shape[0]
            foffset += shape_faces.shape[0]

        else:
            voffsets[idx] = voffset
            foffsets[idx] = foffset

    if not records:
        raise RuntimeError("Scene does not contain a valid smooth mesh")

    device = vertices[0].device
    return MeshData(
        records=records,
        idx_map=idx_map.to(device=device),
        vertices=torch.cat(vertices, dim=0),
        faces=torch.cat(faces, dim=0),
        faces_ref=torch.cat(faces_ref, dim=0),
        face_vertices=torch.cat(face_vertices, dim=0),
        normals=torch.cat(normals, dim=0),
        face_normals=torch.cat(face_normals, dim=0),
        texcoords=torch.cat(texcoords, dim=0),
        face_texcoords=torch.cat(face_texcoords, dim=0),
        voffsets=torch.as_tensor(
            voffsets, dtype=torch.int32, device=device).reshape(-1, 1),
        foffsets=torch.as_tensor(
            foffsets, dtype=torch.int32, device=device),
    )


def compute_faces_area(vertices, face_vertices):
    face_vertices = face_vertices.to(torch.int64)
    v0 = vertices[face_vertices[:, 0]]
    v1 = vertices[face_vertices[:, 1]]
    v2 = vertices[face_vertices[:, 2]]

    e0 = v1 - v0
    e1 = v2 - v0
    area = torch.cross(e0, e1, dim=1)
    area = torch.norm(area, dim=1) / 2
    return area


def sample_triangle(
    vertices: torch.Tensor,
    normals: torch.Tensor,
    texcoords: torch.Tensor,
    sample: torch.Tensor,
):
    sample = point2_to_torch(sample)
    t = torch.sqrt(1 - sample[:, 0])
    u, v = 1.0 - t, sample[:, 1] * t
    bary_coords = torch.stack([1 - u - v, u, v], dim=1)

    ps = dr.zeros(mi.PositionSample3f, sample.shape[0])
    position = torch.sum(vertices * bary_coords.unsqueeze(2), dim=1)
    ps.p = mitsuba_array_from_torch(mi.Point3f, position, 3)
    ps.time = mi.Float(0)
    ps.delta = mi.Bool(False)

    uv = torch.sum(texcoords * bary_coords.unsqueeze(2), dim=1)
    ps.uv = mitsuba_array_from_torch(mi.Point2f, uv, 2)

    e0 = vertices[:, 1] - vertices[:, 0]
    e1 = vertices[:, 2] - vertices[:, 0]
    geometric_normal = torch.cross(e0, e1, dim=1)
    geometric_normal = geometric_normal / torch.clamp(
        torch.norm(geometric_normal, dim=1, keepdim=True),
        min=1e-20,
    )

    normal = torch.sum(normals * bary_coords.unsqueeze(2), dim=1)
    mask = torch.norm(normal, dim=1) > 0
    normal[~mask] = geometric_normal[~mask]
    normal[torch.norm(normal, dim=1) < 1e-5] = 1
    normal = normal / torch.norm(normal, dim=1, keepdim=True)
    normal = torch.where(
        torch.sum(normal * geometric_normal, dim=1, keepdim=True) < 0,
        -normal,
        normal,
    )

    ps.n = mitsuba_array_from_torch(mi.Vector3f, normal, 3)

    edge_lengths = torch.stack(
        (
            torch.norm(e0, dim=1),
            torch.norm(e1, dim=1),
            torch.norm(vertices[:, 2] - vertices[:, 1], dim=1),
        ),
        dim=1,
    )
    max_position = torch.max(torch.abs(vertices), dim=1).values
    position_error = (
        torch.sum(torch.abs(geometric_normal) * max_position, dim=1)
        + torch.sum(edge_lengths, dim=1)
        - torch.min(edge_lengths, dim=1).values
    ) * mi.math.PositionEpsilon
    ps.p_err = mi.Float(position_error.to(torch.float32).contiguous())

    return (
        ps,
        bary_coords[:, 1:].to(torch.float32),
        geometric_normal.to(torch.float32),
    )


def triangular_vertex_count(resolution):
    return (resolution + 1) * (resolution + 2) // 2


def triangular_vertex_index(i, j, resolution):
    return ((2 * resolution + 3 - i) * i) // 2 + j


def build_dyadic_tables(max_level):
    """Build the newly born vertices and ownership maps for each level."""
    new_coordinates = {}
    new_coordinate_indices = {}

    for level in range(1, max_level + 1):
        resolution = 1 << level
        coords = [
            (i, j)
            for i in range(resolution + 1)
            for j in range(resolution - i + 1)
            if (i & 1) or (j & 1)
        ]
        new_coordinates[level] = torch.tensor(coords, dtype=torch.int32)
        new_coordinate_indices[level] = {
            coord: index for index, coord in enumerate(coords)
        }

    tables = {}
    for level in range(1, max_level + 1):
        resolution = 1 << level
        count = triangular_vertex_count(resolution)
        owner_level = torch.empty(count, dtype=torch.int64)
        owner_local = torch.empty(count, dtype=torch.int64)

        for i in range(resolution + 1):
            for j in range(resolution - i + 1):
                index = triangular_vertex_index(i, j, resolution)
                if i == 0 and j == 0:
                    owner_level[index] = 0
                    owner_local[index] = 0
                    continue
                if i == resolution and j == 0:
                    owner_level[index] = 0
                    owner_local[index] = 1
                    continue
                if i == 0 and j == resolution:
                    owner_level[index] = 0
                    owner_local[index] = 2
                    continue

                birth_level = level
                birth_i, birth_j = i, j
                while (
                    birth_level > 1
                    and (birth_i & 1) == 0
                    and (birth_j & 1) == 0
                ):
                    birth_i //= 2
                    birth_j //= 2
                    birth_level -= 1

                owner_level[index] = birth_level
                owner_local[index] = new_coordinate_indices[birth_level][
                    (birth_i, birth_j)
                ]

        tables[level] = (owner_level, owner_local)

    return new_coordinates, tables
    

class VertexFeature(nn.Module):
    
    def __init__(
        self,
        scene: mi.Scene,
        feature_dim=8,
        params: mi.SceneParameters | None = None,
        max_subdivide_level=5,
        max_virtual_ratio=0.5,
    ):
        
        super().__init__()

        max_subdivide_level = int(max_subdivide_level)
        max_virtual_ratio = float(max_virtual_ratio)
        if max_subdivide_level < 0:
            raise ValueError("max_subdivide_level must be non-negative")
        if not np.isfinite(max_virtual_ratio) or max_virtual_ratio <= 0:
            raise ValueError("max_virtual_ratio must be finite and positive")
        
        self.scene: mi.Scene = scene
        self.params: mi.SceneParameters = (
            params if params is not None else mi.traverse(scene)
        )
        self.feature_dim = feature_dim
        self.max_subdivide_level = max_subdivide_level

        mesh_data = extract_mesh_data(scene, self.params)
        self.mesh_records = mesh_data.records
        self.mesh_records_by_position = {
            record.position_key: record for record in self.mesh_records
        }

        self.register_buffer(
            "idx_map", mesh_data.idx_map, persistent=False)
        self.register_buffer(
            "vertices", mesh_data.vertices, persistent=False)
        self.register_buffer(
            "faces", mesh_data.faces, persistent=False)
        self.register_buffer(
            "faces_ref", mesh_data.faces_ref, persistent=False)
        self.register_buffer(
            "face_vertices", mesh_data.face_vertices, persistent=False)
        self.register_buffer(
            "face_normals", mesh_data.face_normals, persistent=False)
        self.register_buffer(
            "face_texcoords", mesh_data.face_texcoords, persistent=False)
        self.register_buffer(
            "faces_area",
            compute_faces_area(
                mesh_data.vertices, mesh_data.face_vertices),
            persistent=False,
        )
        self.register_buffer(
            "normals", mesh_data.normals, persistent=False)
        self.register_buffer(
            "texcoords", mesh_data.texcoords, persistent=False)
        self.register_buffer(
            "voffsets", mesh_data.voffsets, persistent=False)
        self.register_buffer(
            "foffsets", mesh_data.foffsets, persistent=False)
        self.register_buffer(
            "sample_weight_torch",
            torch.empty(0, device=self.faces_area.device),
            persistent=False,
        )

        self.vcnt = mesh_data.vertices.shape[0]
        self.fcnt = mesh_data.faces.shape[0]
        self.max_virtual_vertices = max(
            1, int(np.ceil(self.vcnt * max_virtual_ratio))
        )
        self.register_buffer(
            "subdivide_level",
            torch.zeros(self.fcnt, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "virtual_offsets",
            torch.zeros(self.fcnt, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "virtual_used",
            torch.zeros((), dtype=torch.int64),
            persistent=False,
        )
        self._active_max_level = 0

        new_coordinates, level_tables = build_dyadic_tables(
            self.max_subdivide_level
        )
        self.new_vertex_counts = [0] * (self.max_subdivide_level + 1)
        self.level_prefix_offsets = [0] * (self.max_subdivide_level + 1)
        for level in range(1, self.max_subdivide_level + 1):
            coords = new_coordinates[level]
            owner_level, owner_local = level_tables[level]
            self.new_vertex_counts[level] = coords.shape[0]
            self.level_prefix_offsets[level] = (
                self.level_prefix_offsets[level - 1] + coords.shape[0]
            )
            self.register_buffer(
                f"_new_coordinates_{level}",
                coords,
                persistent=False,
            )
            self.register_buffer(
                f"_owner_level_{level}",
                owner_level,
                persistent=False,
            )
            self.register_buffer(
                f"_owner_local_{level}",
                owner_local,
                persistent=False,
            )
        self.register_buffer(
            "_level_prefix_offsets",
            torch.tensor(self.level_prefix_offsets, dtype=torch.int64),
            persistent=False,
        )

        w_vertex = np.ones(self.fcnt, dtype=np.float32) / self.fcnt
        self.w_area = (self.faces_area / torch.sum(self.faces_area)).cpu().numpy()
        sample_weight = (w_vertex + self.w_area) / 2
        sample_weight = np.maximum(sample_weight, 1e-8)
        sample_weight = sample_weight / sample_weight.sum()
        self.set_sample_weight(sample_weight)

        self.n_params = int(np.ceil(self.vcnt / 32) * 32)
        self.embeddings = nn.Parameter(torch.empty(self.n_params, self.feature_dim))
        torch.nn.init.xavier_uniform_(self.embeddings)

    def avg_area(self):
        resolution = torch.bitwise_left_shift(
            torch.ones_like(self.subdivide_level),
            self.subdivide_level,
        )
        w_vertices = (resolution + 1) * (resolution + 2) // 2
        avg = self.faces_area / w_vertices
        return avg

    def set_sample_weight(self, sample_weight):
        self.sample_weight = np.ascontiguousarray(sample_weight)
        self.sample_distribution = mi.DiscreteDistribution(self.sample_weight)
        self.sample_weight_torch = torch.from_numpy(self.sample_weight).to(
            device=self.faces_area.device
        )

    @torch.no_grad()
    def update_data(
        self,
        params: mi.SceneParameters | None = None,
        dirty_geometry=None,
    ):
        if params is not None:
            self.params = params

        if dirty_geometry is None:
            updates = {
                record.position_key: False
                for record in self.mesh_records
            }
        elif hasattr(dirty_geometry, "items"):
            updates = dirty_geometry
        else:
            updates = {key: False for key in dirty_geometry}

        area_changed = False
        for position_key, update_area in updates.items():
            record = self.mesh_records_by_position.get(position_key)
            if record is None:
                continue

            positions = parameter_tensor(
                self.params,
                record.position_key,
                3,
                self.vertices.dtype,
            )
            if positions.shape[0] != record.position_count:
                raise RuntimeError(
                    f"{record.shape_id}: vertex count changed from "
                    f"{record.position_count} to {positions.shape[0]}"
                )
            self.vertices[record.position_slice].copy_(positions)

            if record.normal_key is not None:
                normals = parameter_tensor(
                    self.params,
                    record.normal_key,
                    3,
                    self.normals.dtype,
                )
                if normals.shape[0] != record.normal_count:
                    raise RuntimeError(
                        f"{record.shape_id}: normal count changed from "
                        f"{record.normal_count} to {normals.shape[0]}"
                    )
                self.normals[record.normal_slice].copy_(normals)

            if update_area:
                face_slice = record.face_slice
                self.faces_area[face_slice].copy_(compute_faces_area(
                    self.vertices,
                    self.face_vertices[face_slice],
                ))
                area_changed = True

        if area_changed:
            self.w_area = (
                self.faces_area / torch.sum(self.faces_area)
            ).cpu().numpy()
            self._update_sampling_weights()
    

    def sample_si(self, sample1: mi.Float, sample2: mi.Point2f, sample3: mi.Point2f):
        face_idx = self.sample_distribution.sample(sample1)
        fidx = mi.Int32(face_idx).torch().cuda()
        sample_pdf = self.sample_weight_torch[fidx] / self.faces_area[fidx]

        if torch.isnan(sample_pdf).any():
            i = torch.isnan(sample_pdf)
            fidx[i] = sample_pdf[~i].argmax().int()
            sample_pdf = self.sample_weight_torch[fidx] / self.faces_area[fidx]

        shape_idx = self.faces_ref[fidx]
        ps, buv, geometric_normal = sample_triangle(
            self.vertices[self.face_vertices[fidx].to(torch.int64)],
            self.normals[self.face_normals[fidx].to(torch.int64)],
            self.texcoords[self.face_texcoords[fidx].to(torch.int64)],
            point2_to_torch(sample2, fidx.shape[0])
        )
        prim_idx = fidx - self.foffsets[shape_idx]
        ps.pdf = mi.Float(1.0)
        
        si: mi.SurfaceInteraction3f = mi.SurfaceInteraction3f(ps, dr.zeros(mi.Color0f))
        si.shape = dr.gather(mi.ShapePtr, self.scene.shapes_dr(), mi.Int(self.idx_map[shape_idx]))
        si.prim_index = mi.UInt32(prim_idx)
        si.t = mi.Float(0)
        si.n = mitsuba_array_from_torch(
            mi.Normal3f, geometric_normal, 3
        )

        active_two_sided = mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.BackSide)
        si.wi = dr.select(
            active_two_sided,
            mi.warp.square_to_uniform_sphere(sample3),
            mi.warp.square_to_uniform_hemisphere(sample3),
        )
        return fidx, sample_pdf, si, mitsuba_array_from_torch(
            mi.Point2f, buv, 2
        )
    

    def _refined_feature_indices(self, face_idx, buv, level):
        """Find the three hierarchical vertices enclosing each surface point."""
        resolution = 1 << level
        safe_buv = buv.clamp(min=0.0, max=1.0)
        safe_buv[:, 1] = torch.minimum(
            safe_buv[:, 1], 1.0 - safe_buv[:, 0])

        p = safe_buv * resolution
        pi = torch.floor(p).to(torch.int64)
        pf = p - pi
        upper = pf.sum(dim=1) > 1.0

        lower = torch.stack(
            [
                pi,
                pi + pi.new_tensor([1, 0]),
                pi + pi.new_tensor([0, 1]),
            ],
            dim=1,
        )
        upper_coords = torch.stack(
            [
                pi + pi.new_tensor([1, 1]),
                pi + pi.new_tensor([0, 1]),
                pi + pi.new_tensor([1, 0]),
            ],
            dim=1,
        )
        coords = torch.where(
            upper.view(-1, 1, 1),
            upper_coords,
            lower,
        )
        invalid_coords = coords.sum(dim=2) > resolution
        coords = torch.where(
            invalid_coords.unsqueeze(2),
            pi.unsqueeze(1),
            coords,
        )

        i, j = coords[..., 0], coords[..., 1]
        lattice_idx = triangular_vertex_index(i, j, resolution)
        owner_level = getattr(self, f"_owner_level_{level}")[lattice_idx]
        owner_local = getattr(self, f"_owner_local_{level}")[lattice_idx]

        face_vertices = self.face_vertices[face_idx]
        corner_idx = torch.gather(
            face_vertices,
            1,
            torch.clamp(owner_local, min=0, max=2),
        )
        virtual_offsets = self.virtual_offsets[face_idx].unsqueeze(1)
        virtual_offsets = virtual_offsets + self._level_prefix_offsets[
            torch.clamp(owner_level - 1, min=0)
        ]
        virtual_idx = (
            self.vcnt
            + virtual_offsets.to(torch.int64)
            + owner_local
        )
        feature_idx = torch.where(
            owner_level == 0,
            corner_idx.to(torch.int64),
            virtual_idx,
        )

        local_uv = torch.where(upper.unsqueeze(1), 1.0 - pf, pf)
        weights = torch.cat(
            [1.0 - local_uv.sum(dim=1, keepdim=True), local_uv],
            dim=1,
        )
        return feature_idx, weights

    def compute_feature_indices(self, face_idx, buv, levels=None):
        face_idx = face_idx.to(torch.int64)
        feature_idx = self.face_vertices[face_idx].to(torch.int64).clone()
        weights = torch.cat(
            [1.0 - buv.sum(dim=1, keepdim=True), buv],
            dim=1,
        )
        if levels is None:
            levels = self.subdivide_level[face_idx]
            if self._active_max_level == 0:
                return feature_idx, weights

        active_max_level = getattr(
            self, "_active_max_level", self.max_subdivide_level)
        for level in range(1, active_max_level + 1):
            mask = levels == level
            refined_idx, refined_weights = self._refined_feature_indices(
                face_idx[mask],
                buv[mask],
                level,
            )
            feature_idx[mask] = refined_idx
            weights[mask] = refined_weights

        return feature_idx, weights

    def _lookup_features(self, face_idx, buv, levels=None):
        feature_idx, weights = self.compute_feature_indices(
            face_idx, buv, levels)
        features = self.embeddings[feature_idx]
        return torch.sum(features * weights.unsqueeze(2), dim=1)

    def finish_subdivide(self):
        remaining = self.max_virtual_vertices - int(self.virtual_used.item())
        active = self.subdivide_level < self.max_subdivide_level
        if not bool(torch.any(active).item()):
            return True
        next_levels = torch.unique(
            self.subdivide_level[active] + 1
        ).cpu().tolist()
        minimum_cost = min(
            self.new_vertex_counts[int(level)]
            for level in next_levels
        )
        return remaining < minimum_cost

    def _update_sampling_weights(self):
        resolution = torch.bitwise_left_shift(
            torch.ones_like(self.subdivide_level),
            self.subdivide_level,
        )
        w_vertices = (resolution + 1) * (resolution + 2) // 2
        w_vertices = w_vertices / w_vertices.sum()
        sample_weight = (
            self.w_area + w_vertices.cpu().numpy()
        ) / 2
        sample_weight = np.maximum(sample_weight, 1e-8)
        sample_weight = sample_weight / sample_weight.sum()
        self.set_sample_weight(sample_weight)

    def refresh_runtime_state(self):
        self._rebuild_runtime_layout(self.subdivide_level)
        self._active_max_level = int(
            self.subdivide_level.max().item()
        ) if self.subdivide_level.numel() > 0 else 0
        self._update_sampling_weights()

    def _runtime_offsets(self, levels):
        levels = levels.to(
            device=self.embeddings.device,
            dtype=torch.int64,
        ).reshape(-1)
        level_counts = self._level_prefix_offsets.to(levels.device)
        per_face_count = level_counts[levels]
        offsets = torch.zeros_like(per_face_count)
        if offsets.numel() > 1:
            offsets[1:] = torch.cumsum(per_face_count[:-1], dim=0)
        return offsets, int(per_face_count.sum().item())

    @torch.no_grad()
    def _rebuild_runtime_layout(self, levels):
        levels = levels.detach().to(
            device=self.embeddings.device,
            dtype=torch.int32,
        ).reshape(-1)
        if levels.numel() != self.fcnt:
            raise ValueError(
                f"Expected {self.fcnt} subdivision levels, "
                f"got {levels.numel()}"
            )
        if bool(torch.any(levels < 0).item()) or bool(
            torch.any(levels > self.max_subdivide_level).item()
        ):
            raise ValueError("Subdivision levels exceed configured limits")

        offsets, virtual_used = self._runtime_offsets(levels)
        self.virtual_offsets = offsets
        self.virtual_used.fill_(virtual_used)
        self.subdivide_level.copy_(levels)
        self._active_max_level = int(levels.max().item()) if levels.numel() else 0

    @torch.no_grad()
    def restore_runtime_state(self, levels):
        """Prepare the parameter shape and runtime offsets before loading."""
        levels = torch.as_tensor(
            levels,
            device=self.embeddings.device,
            dtype=torch.int32,
        ).reshape(-1)
        if levels.numel() != self.fcnt:
            raise ValueError(
                f"Expected {self.fcnt} subdivision levels, "
                f"got {levels.numel()}"
            )
        if bool(torch.any(levels < 0).item()) or bool(
            torch.any(levels > self.max_subdivide_level).item()
        ):
            raise ValueError("Subdivision levels exceed configured limits")
        _, virtual_used = self._runtime_offsets(levels)
        if virtual_used > self.max_virtual_vertices:
            raise ValueError(
                "Checkpoint subdivision state exceeds the virtual-feature "
                "capacity"
            )
        n_params = int(np.ceil((self.vcnt + virtual_used) / 32) * 32)
        if self.embeddings.shape[0] != n_params:
            self.embeddings = nn.Parameter(
                torch.empty(
                    n_params,
                    self.feature_dim,
                    device=self.embeddings.device,
                    dtype=self.embeddings.dtype,
                )
            )
        self.n_params = n_params
        self._rebuild_runtime_layout(levels)
        self._update_sampling_weights()

    @torch.no_grad()
    def _rebuild_embeddings(self, new_levels):
        old_levels = self.subdivide_level.clone()
        old_embeddings = self.embeddings
        offsets, virtual_used = self._runtime_offsets(new_levels)
        device = old_embeddings.device

        virtual_features = torch.empty(
            virtual_used,
            self.feature_dim,
            device=device,
            dtype=old_embeddings.dtype,
        )
        for level in range(1, self.max_subdivide_level + 1):
            face_idx = torch.nonzero(new_levels >= level).reshape(-1)
            if face_idx.numel() == 0:
                continue

            coords = getattr(self, f"_new_coordinates_{level}").to(
                device=device,
                dtype=torch.float32,
            )
            count = coords.shape[0]
            query_face_idx = torch.repeat_interleave(face_idx, count)
            query_buv = coords.repeat((face_idx.numel(), 1))
            query_buv = query_buv / float(1 << level)
            query_levels = old_levels[query_face_idx]
            initialized = self._lookup_features(
                query_face_idx,
                query_buv,
                query_levels,
            )

            local = torch.arange(
                count,
                device=device,
                dtype=torch.int64,
            )
            local = local.unsqueeze(0).expand(face_idx.numel(), -1)
            destination = (
                offsets[face_idx].unsqueeze(1)
                + self.level_prefix_offsets[level - 1]
                + local
            ).reshape(-1)
            virtual_features[destination] = initialized

        n_params = int(np.ceil((self.vcnt + virtual_used) / 32) * 32)
        new_embeddings = nn.Parameter(
            torch.empty(
                n_params,
                self.feature_dim,
                device=device,
                dtype=old_embeddings.dtype,
            )
        )
        torch.nn.init.xavier_uniform_(new_embeddings)
        new_embeddings[:self.vcnt].copy_(old_embeddings[:self.vcnt])
        if virtual_used:
            new_embeddings[
                self.vcnt:self.vcnt + virtual_used
            ].copy_(virtual_features)

        self.embeddings = new_embeddings
        self.n_params = n_params
        self._rebuild_runtime_layout(new_levels)

    def update(self, priorities):
        """Advance selected faces and rebuild the canonical feature layout."""
        priorities = priorities.detach()
        if priorities.numel() != self.fcnt:
            raise ValueError(
                f"Expected {self.fcnt} refinement priorities, "
                f"got {priorities.numel()}"
            )
        levels = self.subdivide_level.detach().cpu().numpy()
        scores = priorities.reshape(-1).cpu().numpy()
        candidates = np.flatnonzero(
            (scores > 0)
            & (levels < self.max_subdivide_level)
        )
        if candidates.size == 0:
            return 0

        order = candidates[
            np.argsort(-scores[candidates], kind="stable")
        ]
        used = int(self.virtual_used.item())
        accepted = []
        for face in order:
            next_level = int(levels[face]) + 1
            count = self.new_vertex_counts[next_level]
            if used + count > self.max_virtual_vertices:
                continue
            accepted.append((int(face), next_level, used, count))
            used += count

        if not accepted:
            return 0

        new_levels = self.subdivide_level.clone()
        for face, next_level, _, _ in accepted:
            new_levels[face] = next_level
        self._rebuild_embeddings(new_levels)

        self._update_sampling_weights()
        print(
            f"Subdivide: refined {len(accepted)} faces, "
            f"virtual vertices {used}/{self.max_virtual_vertices}",
            flush=True,
        )
        return len(accepted)


    def face_idx_from_intersection(
        self,
        shape_idx,
        prim_idx,
        valid_mask,
    ):
        """Build safe global face indices from packed RHS intersection data."""
        shape_idx = shape_idx.to(
            device=self.foffsets.device,
            dtype=torch.int64,
        )
        prim_idx = prim_idx.to(
            device=self.foffsets.device,
            dtype=torch.int64,
        )
        valid_mask = valid_mask.to(
            device=self.foffsets.device,
            dtype=torch.bool,
        )

        # Invalid lanes may contain arbitrary shape/primitive values. Make
        # them safe for the gather below; ``forward`` will keep them masked.
        safe_shape_idx = torch.where(
            valid_mask,
            shape_idx,
            torch.zeros_like(shape_idx),
        ).clamp_(min=0, max=self.foffsets.shape[0] - 1)
        safe_prim_idx = torch.where(
            valid_mask,
            prim_idx,
            torch.zeros_like(prim_idx),
        ).clamp_min_(0)
        return self.foffsets[safe_shape_idx] + safe_prim_idx

    def forward(
        self,
        si,
        buv,
        face_idx=None,
        valid_mask=None,
        profiler=None,
    ):
        # Vertex preparation is part of the enclosing model/render stage.
        # Avoid synchronizing separately for every internal operation.
        timer = lambda _: nullcontext()

        with timer("vertex.prepare"):
            with timer("vertex.index_transfer"):
                with dr.suspend_grad():
                    if face_idx is None:
                        shape_idx = dr.reinterpret_array(
                            mi.Int,
                            dr.reinterpret_array(mi.UInt, si.shape),
                        ).torch()
                        prim_idx = dr.reinterpret_array(
                            mi.Int, si.prim_index).torch()
                        face_idx = self.foffsets[shape_idx] + prim_idx
                    else:
                        face_idx = face_idx.to(
                            device=self.foffsets.device,
                            dtype=torch.int64,
                        ).clone()

                    buv = point2_to_torch(buv, face_idx.shape[0])
                    buv[:, 0].clamp_(min=0, max=1)
                    buv[:, 1].clamp_(min=0)
                    buv[:, 1] = torch.minimum(
                        buv[:, 1], 1 - buv[:, 0])
                    if valid_mask is None:
                        mask = si.is_valid().torch().to(torch.bool)
                    else:
                        mask = valid_mask.to(
                            device=face_idx.device,
                            dtype=torch.bool,
                        )
                    if mask.shape[0] != face_idx.shape[0]:
                        mask = torch.ones(
                            face_idx.shape[0],
                            dtype=torch.bool,
                            device=mask.device,
                        )
                    face_idx[~mask] = 0

            with timer("vertex.face_index"):
                mask = mask & (face_idx >= 0) & (face_idx < self.fcnt)
                face_idx[~mask] = 0

            with timer("vertex.feature_indices"):
                feature_idx, weights = self.compute_feature_indices(
                    face_idx, buv)

            with timer("vertex.validate"):
                mask = (
                    mask
                    & ~torch.any(feature_idx < 0, dim=1)
                    & ~torch.any(feature_idx >= self.n_params, dim=1)
                )
                feature_idx[~mask] = 0

        with timer("vertex.lookup"):
            x = self.embeddings[feature_idx]
            x = torch.sum(x * weights.unsqueeze(2), dim=1)
        return x
