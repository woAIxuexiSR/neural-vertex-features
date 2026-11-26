import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("MITSUBA_VARIANT", "scalar_rgb")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from encoding.vertex_feature import (
    MeshRecord,
    VertexFeature,
    build_dyadic_tables,
    indexed_faces,
)


def available_devices():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def make_feature(
    max_level=5,
    feature_dim=4,
    virtual_budget=1024,
    device=torch.device("cpu"),
):
    coordinates, tables = build_dyadic_tables(max_level)
    feature = VertexFeature.__new__(VertexFeature)
    nn.Module.__init__(feature)
    feature.max_subdivide_level = max_level
    feature.vcnt = 3
    feature.fcnt = 1
    feature.max_virtual_vertices = virtual_budget
    feature.feature_dim = feature_dim
    feature.face_vertices = torch.tensor(
        [[0, 1, 2]], dtype=torch.int32, device=device)
    feature.register_buffer(
        "subdivide_level",
        torch.zeros(1, dtype=torch.int32, device=device),
    )
    feature.register_buffer(
        "level_offsets",
        torch.full(
            (1, max_level),
            -1,
            dtype=torch.int32,
            device=device,
        ),
    )
    feature.register_buffer(
        "virtual_used",
        torch.zeros((), dtype=torch.int64, device=device),
    )
    feature.new_vertex_counts = [0] * (max_level + 1)

    for level in range(1, max_level + 1):
        owner_level, owner_local = tables[level]
        feature.new_vertex_counts[level] = coordinates[level].shape[0]
        feature.register_buffer(
            f"_new_coordinates_{level}",
            coordinates[level].to(device),
            persistent=False,
        )
        feature.register_buffer(
            f"_owner_level_{level}",
            owner_level.to(device),
            persistent=False,
        )
        feature.register_buffer(
            f"_owner_local_{level}",
            owner_local.to(device),
            persistent=False,
        )

    feature.embeddings = nn.Parameter(torch.randn(
        feature.vcnt + virtual_budget,
        feature_dim,
        device=device,
    ))
    feature._update_sampling_weights = lambda: None
    return feature, coordinates


def random_barycentrics(count, device=torch.device("cpu")):
    samples = torch.rand(count, 2, device=device)
    samples[:, 1] *= 1 - samples[:, 0]
    return samples


class DyadicVertexFeatureTest(unittest.TestCase):
    def test_packed_faces_use_separate_position_indices(self):
        params = {
            "mesh.position_index": torch.tensor(
                [0, 1, 1, 2], dtype=torch.uint32),
        }
        packed_faces = torch.tensor(
            [[0, 1, 2], [2, 3, 0]], dtype=torch.int32)

        position_faces = indexed_faces(
            params,
            "mesh.position_index",
            packed_faces,
            value_count=3,
        )

        self.assertTrue(torch.equal(
            position_faces,
            torch.tensor([[0, 1, 1], [1, 2, 0]]),
        ))

    def test_geometry_refresh_updates_only_dirty_slices(self):
        feature = VertexFeature.__new__(VertexFeature)
        nn.Module.__init__(feature)
        record_a = MeshRecord(
            shape_id="a",
            position_key="a.positions",
            normal_key="a.normals",
            texcoord_key=None,
            position_start=0,
            position_count=2,
            normal_start=0,
            normal_count=2,
            texcoord_start=0,
            texcoord_count=2,
            face_start=0,
            face_count=1,
        )
        record_b = MeshRecord(
            shape_id="b",
            position_key="b.positions",
            normal_key=None,
            texcoord_key=None,
            position_start=2,
            position_count=2,
            normal_start=2,
            normal_count=2,
            texcoord_start=2,
            texcoord_count=2,
            face_start=1,
            face_count=1,
        )
        feature.mesh_records = [record_a, record_b]
        feature.mesh_records_by_position = {
            record.position_key: record
            for record in feature.mesh_records
        }
        feature.register_buffer(
            "vertices", torch.zeros(4, 3))
        feature.register_buffer(
            "normals", torch.zeros(4, 3))
        feature.register_buffer(
            "face_vertices",
            torch.tensor([[0, 1, 0], [2, 3, 2]], dtype=torch.int32),
        )
        feature.register_buffer(
            "faces_area", torch.zeros(2))
        feature._update_sampling_weights = lambda: None

        params = {
            "a.positions": torch.tensor(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            "a.normals": torch.tensor(
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            "b.positions": torch.full((2, 3), 7.0),
        }
        feature.update_data(params, {"a.positions": False})

        self.assertTrue(torch.equal(
            feature.vertices[:2], params["a.positions"]))
        self.assertTrue(torch.equal(
            feature.normals[:2], params["a.normals"]))
        self.assertEqual(feature.vertices[2:].abs().sum().item(), 0.0)

    def test_level_vertex_counts(self):
        coordinates, _ = build_dyadic_tables(5)
        self.assertEqual(
            [coordinates[level].shape[0] for level in range(1, 6)],
            [3, 9, 30, 108, 408],
        )

    def test_linear_field_is_exact_at_every_level(self):
        for device in available_devices():
            with self.subTest(device=device):
                feature, coordinates = make_feature(
                    max_level=5,
                    feature_dim=1,
                    device=device,
                )
                feature.level_offsets[0] = torch.tensor(
                    [0, 3, 12, 42, 150],
                    dtype=torch.int32,
                    device=device,
                )
                with torch.no_grad():
                    feature.embeddings[:3, 0] = torch.tensor(
                        [0.0, 1.0, 2.0], device=device)
                    offset = 0
                    for level in range(1, 6):
                        resolution = 1 << level
                        uv = coordinates[level].to(device).float() / resolution
                        count = uv.shape[0]
                        feature.embeddings[
                            feature.vcnt + offset:
                            feature.vcnt + offset + count,
                            0,
                        ] = uv[:, 0] + 2 * uv[:, 1]
                        offset += count

                boundary = torch.tensor(
                    [
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [0.5, 0.0],
                        [0.0, 0.5],
                        [0.5, 0.5],
                        [0.25, 0.75],
                    ],
                    device=device,
                )
                samples = torch.cat(
                    [random_barycentrics(20000, device), boundary],
                    dim=0,
                )
                face_idx = torch.zeros(
                    samples.shape[0],
                    dtype=torch.int64,
                    device=device,
                )
                expected = samples[:, 0] + 2 * samples[:, 1]
                for level in range(6):
                    levels = torch.full(
                        (samples.shape[0],),
                        level,
                        dtype=torch.int32,
                        device=device,
                    )
                    actual = feature._lookup_features(
                        face_idx, samples, levels)[:, 0]
                    self.assertLess(
                        (actual - expected).abs().max().item(), 2e-5)

    def test_refinement_is_append_only_and_preserves_field(self):
        for device in available_devices():
            with self.subTest(device=device):
                torch.manual_seed(7)
                feature, _ = make_feature(
                    max_level=5,
                    device=device,
                )
                optimizer = torch.optim.Adam(
                    feature.parameters(), lr=1e-2)

                optimizer.zero_grad(set_to_none=True)
                feature.embeddings[:3].square().sum().backward()
                optimizer.step()
                parameter_id = id(feature.embeddings)
                optimizer_state_id = id(
                    optimizer.state[feature.embeddings]["exp_avg"])

                feature.update(torch.tensor(
                    [10], dtype=torch.int32, device=device))
                level_1_offset = int(feature.level_offsets[0, 0])
                with torch.no_grad():
                    start = feature.vcnt + level_1_offset
                    feature.embeddings[start:start + 3].normal_()

                boundary = torch.tensor(
                    [
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [0.5, 0.5],
                        [0.25, 0.75],
                    ],
                    device=device,
                )
                samples = torch.cat(
                    [random_barycentrics(20000, device), boundary],
                    dim=0,
                )
                face_idx = torch.zeros(
                    samples.shape[0],
                    dtype=torch.int64,
                    device=device,
                )
                expected_offsets = [0, 3, 12, 42, 150]
                for next_level in range(2, 6):
                    before = feature._lookup_features(
                        face_idx, samples).detach().clone()
                    feature.update(torch.tensor(
                        [10], dtype=torch.int32, device=device))
                    after = feature._lookup_features(
                        face_idx, samples).detach().clone()
                    self.assertLess(
                        (before - after).abs().max().item(), 5e-6)

                    offset = int(
                        feature.level_offsets[0, next_level - 1])
                    self.assertEqual(
                        offset, expected_offsets[next_level - 1])
                    if next_level < feature.max_subdivide_level:
                        count = feature.new_vertex_counts[next_level]
                        with torch.no_grad():
                            start = feature.vcnt + offset
                            feature.embeddings[
                                start:start + count
                            ].normal_()

                self.assertEqual(id(feature.embeddings), parameter_id)
                self.assertEqual(
                    id(optimizer.state[feature.embeddings]["exp_avg"]),
                    optimizer_state_id,
                )
                self.assertEqual(
                    int(feature.level_offsets[0, 0]), level_1_offset)
                self.assertEqual(int(feature.virtual_used), 558)

                optimizer.zero_grad(set_to_none=True)
                feature._lookup_features(
                    torch.tensor([0], device=device),
                    torch.tensor([[0.5, 0.0]], device=device),
                ).sum().backward()
                start = feature.vcnt + level_1_offset
                self.assertGreater(
                    feature.embeddings.grad[
                        start:start + 3
                    ].abs().sum().item(),
                    0.0,
                )

    def test_virtual_pool_limit_is_respected(self):
        feature, _ = make_feature(
            max_level=3,
            virtual_budget=11,
        )

        self.assertEqual(
            feature.update(torch.tensor([1], dtype=torch.int32)),
            1,
        )
        self.assertEqual(
            feature.update(torch.tensor([1], dtype=torch.int32)),
            0,
        )
        self.assertEqual(int(feature.subdivide_level[0]), 1)
        self.assertEqual(int(feature.virtual_used), 3)
        self.assertTrue(feature.finish_subdivide())


if __name__ == "__main__":
    unittest.main()
