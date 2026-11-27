import numpy as np
import torch
import torch.nn as nn


class HashGrid(nn.Module):
    """PyTorch hash-grid encoding retained for NPMixtures."""

    def __init__(
        self,
        input_dim=3,
        num_levels=8,
        level_dim=2,
        per_level_scale=2,
        base_resolution=16,
        log2_hashmap_size=19,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_levels = num_levels
        self.level_dim = level_dim
        self.per_level_scale = per_level_scale
        self.base_resolution = base_resolution
        self.log2_hashmap_size = log2_hashmap_size

        self.output_dim = num_levels * level_dim
        self.max_params = 2 ** log2_hashmap_size

        offsets = []
        offset = 0
        for level in range(num_levels):
            resolution = int(
                np.ceil(base_resolution * (per_level_scale ** level))
            )
            params_in_level = min(
                self.max_params, resolution ** input_dim)
            params_in_level = int(
                np.ceil(params_in_level / 32) * 32)
            offset += params_in_level
            offsets.append(offset)

        self.register_buffer(
            "offsets", torch.tensor(offsets, dtype=torch.int32))
        self.register_buffer(
            "used", torch.zeros(offset, dtype=torch.bool))
        self.register_buffer(
            "bin_mask", self._build_bin_mask(input_dim))
        self.register_buffer(
            "primes",
            torch.tensor(
                [
                    1,
                    2654435761,
                    805459861,
                    3674653429,
                    2097192037,
                    1434869437,
                    2165219737,
                    122420729,
                    163227661,
                    217636919,
                    290182597,
                ],
                dtype=torch.int64,
            ),
        )

        self.n_params = offset * level_dim
        self.embeddings = nn.Parameter(
            torch.empty(offset, level_dim))
        nn.init.xavier_uniform_(self.embeddings)

    @staticmethod
    def _build_bin_mask(input_dim):
        neighbor_count = 1 << input_dim
        neighbors = np.arange(
            neighbor_count, dtype=np.int64).reshape((-1, 1))
        dimensions = np.arange(
            input_dim, dtype=np.int64).reshape((1, -1))
        return torch.tensor(
            (neighbors & (1 << dimensions)) == 0,
            dtype=torch.bool,
        )

    def fast_hash(self, indices, hash_size):
        dimension = indices.shape[-1]
        indices = (
            indices * self.primes[:dimension]
        ) & 0xFFFFFFFF
        for axis in range(1, dimension):
            indices[..., 0] ^= indices[..., axis]
        return indices[..., 0] % hash_size

    def forward(self, inputs):
        outputs = []
        for level in range(self.num_levels):
            resolution = int(
                np.ceil(
                    self.base_resolution
                    * (self.per_level_scale ** level)
                )
            )
            position = inputs * resolution
            lower = position.long()
            fraction = position - lower.float().detach()
            lower = lower.unsqueeze(dim=-2)
            fraction = fraction.unsqueeze(dim=-2)

            neighbors = torch.where(
                self.bin_mask, lower, lower + 1)
            offset = 0 if level == 0 else self.offsets[level - 1]
            params_in_level = self.offsets[level] - offset
            feature_indices = (
                self.fast_hash(neighbors, params_in_level) + offset
            )
            neighbor_features = self.embeddings[feature_indices]
            self.used[feature_indices] = True

            weights = torch.where(
                self.bin_mask, 1 - fraction, fraction)
            weights = weights.prod(dim=-1, keepdim=True)
            outputs.append(
                torch.sum(
                    neighbor_features * weights,
                    dim=-2,
                )
            )

        return torch.cat(outputs, dim=-1)
