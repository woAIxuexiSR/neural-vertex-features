import torch
import mitsuba as mi
import drjit as dr
import torch.nn as nn
import numpy as np
import os
from contextlib import nullcontext

from dscene.sample import valid_shape
from tqdm import tqdm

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


def _parameter_array(params, key, channels, dtype):
    value = params[key]
    array = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
    array = np.asarray(array).reshape(-1, channels)
    return array.astype(dtype, copy=False)


def _parameter_index(params, key):
    value = params[key]
    array = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
    return np.asarray(array).reshape(-1).astype(np.int64, copy=False)


def _resolve_corner_indices(
    params,
    key,
    corner_faces,
    value_count,
    fallback=None,
):
    """Resolve Mitsuba's optional per-vertex attribute index table."""
    corner_faces = np.asarray(corner_faces, dtype=np.int64)
    if corner_faces.size == 0:
        return corner_faces

    if key in params.keys():
        index = _parameter_index(params, key)
        if index.size:
            max_corner = int(corner_faces.max())
            if max_corner >= index.size:
                raise RuntimeError(
                    f"{key}: face references vertex {max_corner}, "
                    f"but the index table has only {index.size} entries"
                )
            resolved = index[corner_faces]
            if resolved.min() < 0 or resolved.max() >= value_count:
                raise RuntimeError(
                    f"{key}: resolved indices are outside "
                    f"[0, {value_count})"
                )
            return resolved

    if corner_faces.max() < value_count:
        return corner_faces

    if fallback is not None:
        fallback = np.asarray(fallback, dtype=np.int64)
        if fallback.size and fallback.min() >= 0 and fallback.max() < value_count:
            return fallback

    raise RuntimeError(
        f"{key}: {value_count} values cannot cover face vertex "
        f"index {int(corner_faces.max())}"
    )


def extract_data(scene: mi.Scene, params: mi.SceneParameters):

    shape_ptrs = scene.shapes_dr()
    shape_idx = dr.reinterpret_array(
        mi.Int, dr.reinterpret_array(mi.UInt, shape_ptrs))
    shape_ids = [[shape_ptr.id(), shape_ptr, shape_idx[i]] for i, shape_ptr in enumerate(shape_ptrs)]
    parameter_keys = set(params.keys())

    num_shapes = len(scene.shapes())
    idx_map = torch.zeros(num_shapes + 1, dtype=torch.int32)
    for i in range(num_shapes):
        idx_map[shape_idx[i]] = i

    vertices, faces, faces_ref = [], [], []
    normals, face_normals = [], []
    texcoords, face_texcoords = [], []
    voffsets = np.zeros(num_shapes + 1, dtype=np.int32)
    noffsets = np.zeros(num_shapes + 1, dtype=np.int32)
    toffsets = np.zeros(num_shapes + 1, dtype=np.int32)
    foffsets = np.zeros(num_shapes + 1, dtype=np.int32)
    voffset, noffset, toffset, foffset = 0, 0, 0, 0
    for i, [shape_id, shape_ptr, idx] in enumerate(sorted(shape_ids, key=lambda x: x[0])):
        if valid_shape(shape_ptr):

            shape_name = str(shape_id)
            shape_vertices = _parameter_array(
                params, shape_name + ".positions", 3, np.float32)
            raw_faces = _parameter_array(
                params, shape_name + ".faces", 3, np.int64)
            shape_faces = _resolve_corner_indices(
                params,
                shape_name + ".position_index",
                raw_faces,
                shape_vertices.shape[0],
            )
            shape_faces_ref = np.full(
                shape_faces.shape[0], idx, dtype=np.int32)
            normals_key = shape_name + ".normals"
            if normals_key in parameter_keys:
                shape_normals = _parameter_array(
                    params, normals_key, 3, np.float32)
            else:
                shape_normals = np.zeros(
                    (shape_vertices.shape[0], 3), dtype=np.float32)
            if shape_normals.shape[0] == 0:
                shape_normals = np.zeros(
                    (shape_vertices.shape[0], 3), dtype=np.float32)
                normals_key = None
            if normals_key is None:
                shape_normal_faces = shape_faces
            else:
                shape_normal_faces = _resolve_corner_indices(
                    params,
                    shape_name + ".normal_index",
                    raw_faces,
                    shape_normals.shape[0],
                    fallback=shape_faces,
                )
            texcoords_key = shape_name + ".texcoords"
            if texcoords_key in parameter_keys:
                shape_texcoords = _parameter_array(
                    params, texcoords_key, 2, np.float32)
            else:
                shape_texcoords = np.zeros(
                    (shape_vertices.shape[0], 2), dtype=np.float32)
            if shape_texcoords.shape[0] == 0:
                shape_texcoords = np.zeros(
                    (shape_vertices.shape[0], 2), dtype=np.float32)
                texcoords_key = None
            if texcoords_key is None:
                shape_texcoord_faces = shape_faces
            else:
                # Mitsuba stores texcoords per split vertex, unlike positions.
                shape_texcoord_faces = _resolve_corner_indices(
                    params,
                    shape_name + ".texcoord_index",
                    raw_faces,
                    shape_texcoords.shape[0],
                    fallback=raw_faces,
                )
            vertices.append(shape_vertices)
            faces.append(shape_faces.astype(np.int32, copy=False))
            faces_ref.append(shape_faces_ref)
            normals.append(shape_normals)
            face_normals.append(shape_normal_faces.astype(np.int32, copy=False))
            texcoords.append(shape_texcoords)
            face_texcoords.append(
                shape_texcoord_faces.astype(np.int32, copy=False))

            voffsets[idx] = voffset
            noffsets[idx] = noffset
            toffsets[idx] = toffset
            foffsets[idx] = foffset
            voffset += shape_vertices.shape[0]
            noffset += shape_normals.shape[0]
            toffset += shape_texcoords.shape[0]
            foffset += shape_faces.shape[0]

        else:
            voffsets[idx] = voffset
            noffsets[idx] = noffset
            toffsets[idx] = toffset
            foffsets[idx] = foffset

    vertices = torch.from_numpy(np.concatenate(vertices, axis=0))
    faces = torch.from_numpy(np.concatenate(faces, axis=0, dtype=np.int32))
    faces_ref = torch.from_numpy(np.concatenate(faces_ref, axis=0, dtype=np.int32))
    normals = torch.from_numpy(np.concatenate(normals, axis=0))
    face_normals = torch.from_numpy(
        np.concatenate(face_normals, axis=0, dtype=np.int32))
    texcoords = torch.from_numpy(np.concatenate(texcoords, axis=0))
    face_texcoords = torch.from_numpy(
        np.concatenate(face_texcoords, axis=0, dtype=np.int32))
    voffsets = torch.tensor(voffsets, dtype=torch.int32).reshape(-1, 1)
    noffsets = torch.tensor(noffsets, dtype=torch.int32).reshape(-1, 1)
    toffsets = torch.tensor(toffsets, dtype=torch.int32).reshape(-1, 1)
    foffsets = torch.tensor(foffsets, dtype=torch.int32)
    
    return (
        idx_map,
        vertices,
        faces,
        faces_ref,
        normals,
        face_normals,
        texcoords,
        face_texcoords,
        voffsets,
        noffsets,
        toffsets,
        foffsets,
    )


def compute_faces_area(vertices, voffsets, faces, faces_ref):
    vertices_idx = faces + voffsets[faces_ref]
    v0 = vertices[vertices_idx[:, 0]]
    v1 = vertices[vertices_idx[:, 1]]
    v2 = vertices[vertices_idx[:, 2]]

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


def vertex_index(i, j, k):
    return (2 * k.view(-1) + 5 - i) * i // 2 + j

# find index in the subdivided triangle
# uv: [N, 2], k: [N, 1]
def get_fidx(uv, k):

    p = uv * (k + 1).view(-1, 1)
    pi = p.int()
    pf = p - pi.float()

    mask = pf.sum(dim=1) > 1
    i1 = vertex_index(pi[:, 0] + 1, pi[:, 1], k)
    i2 = vertex_index(pi[:, 0], pi[:, 1] + 1, k)
    i3 = vertex_index(pi[:, 0], pi[:, 1], k)
    i1[mask] = vertex_index(pi[:, 0], pi[:, 1] + 1, k)[mask]
    i2[mask] = vertex_index(pi[:, 0] + 1, pi[:, 1], k)[mask]
    i3[mask] = vertex_index(pi[:, 0] + 1, pi[:, 1] + 1, k)[mask]

    bary_coords = pf
    bary_coords[mask] = 1 - pf[mask]
    indices = torch.stack([i3, i1, i2], dim=1).reshape(-1, 3)
    return indices, bary_coords


def generate_grid(k):
    i, j = torch.meshgrid(
        torch.arange(k + 2, device=k.device), 
        torch.arange(k + 2, device=k.device),
        indexing='ij'
    )
    mask = i + j <= k + 1

    corner_mask = ~(
        ((i == 0) & (j == 0)) |
        ((i == 0) & (j == k + 1)) |
        ((i == k + 1) & (j == 0))
    )

    final_mask = mask & corner_mask
    coords = torch.stack([i[final_mask], j[final_mask]], dim=-1)
    return coords
    

class VertexFeature(nn.Module):
    
    def __init__(self, scene: mi.Scene, feature_dim=8):
        
        super().__init__()
        
        self.scene: mi.Scene = scene
        self.params: mi.SceneParameters = mi.traverse(scene)
        self.feature_dim = feature_dim

        (
            idx_map,
            vertices,
            faces,
            faces_ref,
            normals,
            face_normals,
            texcoords,
            face_texcoords,
            voffsets,
            noffsets,
            toffsets,
            foffsets,
        ) = extract_data(scene, self.params)

        self.idx_map = idx_map.cuda()
        self.vertices = vertices.cuda()
        self.faces = faces.cuda()
        self.faces_ref = faces_ref.cuda()
        self.faces_area = compute_faces_area(vertices, voffsets, faces, faces_ref).cuda()
        self.normals = normals.cuda()
        self.face_normals = face_normals.cuda()
        self.texcoords = texcoords.cuda()
        self.face_texcoords = face_texcoords.cuda()
        self.voffsets = voffsets.cuda()
        self.noffsets = noffsets.cuda()
        self.toffsets = toffsets.cuda()
        self.foffsets = foffsets.cuda()

        self.vcnt = vertices.shape[0]
        self.fcnt = faces.shape[0]
        self.subdivide_level = torch.zeros(self.fcnt, dtype=torch.int32).cuda()
        self.virtual_offsets = torch.zeros(self.fcnt, dtype=torch.int32).cuda()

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
        w_vertices = (self.subdivide_level + 2) * (self.subdivide_level + 3) // 2
        avg = self.faces_area / w_vertices
        return avg

    def set_sample_weight(self, sample_weight):
        self.sample_weight = np.ascontiguousarray(sample_weight)
        self.sample_distribution = mi.DiscreteDistribution(self.sample_weight)
        self.sample_weight_torch = torch.from_numpy(self.sample_weight).to(
            device=self.faces_area.device
        )

    def update_data(self, scene: mi.Scene, params: mi.SceneParameters):
        
        self.scene = scene
        self.params = params
        
        (
            _,
            vertices,
            _,
            _,
            normals,
            face_normals,
            texcoords,
            face_texcoords,
            _,
            _,
            _,
            _,
        ) = extract_data(scene, params)
        
        self.vertices = vertices.cuda()
        self.normals = normals.cuda()
        self.face_normals = face_normals.cuda()
        self.texcoords = texcoords.cuda()
        self.face_texcoords = face_texcoords.cuda()
    

    def sample_si(self, sample1: mi.Float, sample2: mi.Point2f, sample3: mi.Point2f):
        face_idx = self.sample_distribution.sample(sample1)
        fidx = mi.Int32(face_idx).torch().cuda()
        sample_pdf = self.sample_weight_torch[fidx] / self.faces_area[fidx]

        if torch.isnan(sample_pdf).any():
            i = torch.isnan(sample_pdf)
            fidx[i] = sample_pdf[~i].argmax().int()
            sample_pdf = self.sample_weight_torch[fidx] / self.faces_area[fidx]

        shape_idx = self.faces_ref[fidx]
        vertices_idx = self.voffsets[shape_idx] + self.faces[fidx]
        normals_idx = (
            self.noffsets[shape_idx] + self.face_normals[fidx]
        )
        texcoords_idx = (
            self.toffsets[shape_idx] + self.face_texcoords[fidx]
        )
        ps, buv, geometric_normal = sample_triangle(
            self.vertices[vertices_idx],
            self.normals[normals_idx],
            self.texcoords[texcoords_idx],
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
    

    # shape_idx: [N], face_idx: [N], buv: [N, 2]
    def compute_feature_idx(self, shape_idx, face_idx, buv):
        vertices_idx = self.voffsets[shape_idx] + self.faces[face_idx]

        k = self.subdivide_level[face_idx]
        fidx, uv = get_fidx(buv, k)

        feature_idx = torch.zeros_like(vertices_idx, dtype=torch.int32)
        
        # real vertex
        mask0 = (fidx == 0)
        feature_idx[mask0] = vertices_idx[:, 0].unsqueeze(1).expand(-1, 3)[mask0]
        mask1 = (fidx == k.view(-1, 1) + 1)
        feature_idx[mask1] = vertices_idx[:, 2].unsqueeze(1).expand(-1, 3)[mask1]
        mask2 = (fidx == ((k + 2) * (k + 3) // 2 - 1).view(-1, 1))
        feature_idx[mask2] = vertices_idx[:, 1].unsqueeze(1).expand(-1, 3)[mask2]
        fidx[mask0 | mask1 | mask2] = -1
        
        # virtual vertex
        fidx[fidx > k.view(-1, 1) + 1] -= 1
        fidx -= 1
        feature_idx[fidx >= 0] = (self.vcnt + self.virtual_offsets[face_idx].view(-1, 1) + fidx)[fidx >= 0]

        return feature_idx, uv

    def finish_subdivide(self):
        v_vert = (self.subdivide_level + 2) * (self.subdivide_level + 3) // 2 - 3
        return (v_vert.sum() / self.vcnt > 0.5)

    def update(self, level):

        new_level = torch.clamp(self.subdivide_level + level, 0, 30)
        self.generate_feature(new_level)
        self.subdivide_level = new_level

        w_vertices = (self.subdivide_level + 2) * (self.subdivide_level + 3) // 2
        w_vertices = w_vertices / w_vertices.sum()
        sample_weight = (self.w_area + w_vertices.cpu().numpy()) / 2
        sample_weight = np.maximum(sample_weight, 1e-8)
        sample_weight = sample_weight / sample_weight.sum()
        self.set_sample_weight(sample_weight)

    def generate_feature(self, new_level):
        shape_idx = torch.zeros((0, 1), dtype=torch.int32)
        face_idx = torch.zeros((0, 1), dtype=torch.int32)
        buv = torch.zeros((0, 2), dtype=torch.float32).cuda()
        offsets = torch.zeros(self.fcnt, dtype=torch.int32)
        offset = 0
        # for i in tqdm(range(self.fcnt)):
        for i in range(self.fcnt):
            if new_level[i] == 0:
                offsets[i] = offset
                offset += 0
                continue

            si, fi = self.faces_ref[i], i
            coords = generate_grid(new_level[i]) / (new_level[i] + 1)
            
            shape_idx = torch.cat([shape_idx, torch.full((coords.shape[0], 1), si, dtype=torch.int32)], dim=0)
            face_idx = torch.cat([face_idx, torch.full((coords.shape[0], 1), fi, dtype=torch.int32)], dim=0)
            buv = torch.cat([buv, coords], dim=0)
            
            offsets[i] = offset
            offset += coords.shape[0]

        feature_idx, uv = self.compute_feature_idx(shape_idx.view(-1).cuda(), face_idx.view(-1).cuda(), buv)
        feature_idx[torch.any((feature_idx >= self.n_params), dim=1)] = 0
        x = self.embeddings[feature_idx]
        uv = torch.cat([1 - uv.sum(dim=1).unsqueeze(1), uv], dim=1)
        x = torch.sum(x * uv.unsqueeze(2), dim=1)

        with torch.no_grad():
            old_embeddings = self.embeddings.clone()
            n_params = int(np.ceil((self.vcnt + x.shape[0]) / 32) * 32)
            self.embeddings = nn.Parameter(torch.empty(n_params, self.feature_dim).cuda())
            self.embeddings[:self.vcnt] = old_embeddings[:self.vcnt]
            self.embeddings[self.vcnt:self.vcnt+x.shape[0]] = x
            self.n_params = n_params
            self.virtual_offsets = offsets.cuda()


    def forward(self, si, buv, profiler=None):
        timer = (
            profiler.measure
            if profiler is not None
            else lambda _: nullcontext()
        )

        with timer("vertex.prepare"):
            with dr.suspend_grad():
                shape_idx = dr.reinterpret_array(
                    mi.Int, dr.reinterpret_array(mi.UInt, si.shape)).torch()
                prim_idx = dr.reinterpret_array(mi.Int, si.prim_index).torch()
                buv = point2_to_torch(buv, shape_idx.numel())
                buv[:, 0] = torch.clamp(buv[:, 0], min=0, max=1)
                buv[:, 1] = torch.clamp(
                    buv[:, 1],
                    min=torch.zeros_like(buv[:, 1]),
                    max=1 - buv[:, 0],
                )
                mask = si.is_valid().torch().to(torch.bool)
                if mask.shape[0] != shape_idx.shape[0]:
                    mask = torch.ones(
                        shape_idx.shape[0],
                        dtype=torch.bool,
                        device=mask.device,
                    )
                shape_idx[~mask] = 0

            face_idx = self.foffsets[shape_idx] + prim_idx
            mask = mask & (face_idx < self.fcnt)
            face_idx[~mask] = 0
            feature_idx, uv = self.compute_feature_idx(
                shape_idx, face_idx, buv)
            mask = mask & ~torch.any(
                (feature_idx >= self.n_params), dim=1)
            feature_idx[~mask] = 0

        with timer("vertex.lookup"):
            x = self.embeddings[feature_idx]
            uv = torch.cat(
                [1 - uv.sum(dim=1).unsqueeze(1), uv], dim=1)
            x = torch.sum(x * uv.unsqueeze(2), dim=1)
        return x
