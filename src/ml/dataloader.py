"""Load prepared grid cells as variable-length PyTorch examples."""

import json
import operator
import random
from bisect import bisect_left, bisect_right
from collections import OrderedDict, defaultdict
from itertools import accumulate, batched, zip_longest
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler, Subset


class GridCellDataset(Dataset):
    """Memory-map prepared shards and normalize only the requested candidate rows."""

    def __init__(self, root, split, *, resolutions=None, shard_cache_size=32):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown dataset split: {split}")
        if shard_cache_size < 1:
            raise ValueError("shard_cache_size must be positive")
        self.root = Path(root).resolve()
        self.split = split
        self.shard_cache_size = shard_cache_size
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        normalization = json.loads((self.root / "normalization.json").read_text(encoding="utf-8"))
        if manifest["format_version"] != 1:
            raise ValueError("Unsupported prepared dataset format")
        self.feature_names = tuple(manifest["feature_names"])
        if self.feature_names != tuple(normalization["feature_names"]):
            raise ValueError("Manifest and normalization feature orders differ")
        self._mean = np.asarray(normalization["mean"], dtype=np.float64)
        self._scale = np.asarray(normalization["scale"], dtype=np.float64)
        if (self._mean.shape != (len(self.feature_names),) or self._scale.shape != self._mean.shape
                or not np.isfinite(self._mean).all() or not np.isfinite(self._scale).all()
                or np.any(self._scale <= 0)):
            raise ValueError("Invalid training normalization parameters")

        selected = None if resolutions is None else set(resolutions)
        self.shards = sorted(
            (shard for shard in manifest["shards"]
             if shard["split"] == split and shard["cells"] > 0
             and (selected is None or shard["resolution"] in selected)),
            key=lambda shard: (shard["resolution"], shard["path"]),
        )
        self._ends = list(accumulate(shard["cells"] for shard in self.shards))
        self._meshes = {int(key): mesh for key, mesh in manifest["meshes"].items() if mesh["split"] == split}
        self._cache = OrderedDict()

    def __len__(self):
        return self._ends[-1] if self._ends else 0

    def __getstate__(self):
        # Spawned workers open their own file mappings instead of pickling mapped data.
        return {**self.__dict__, "_cache": OrderedDict()}

    def _shard_arrays(self, shard_index):
        if shard_index not in self._cache:
            directory = self.root / self.shards[shard_index]["path"]
            self._cache[shard_index] = {
                name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                for name in ("cells", "offsets", "features", "rmse", "candidate_indices")
            }
            if len(self._cache) > self.shard_cache_size:
                self._cache.popitem(last=False)
        self._cache.move_to_end(shard_index)
        return self._cache[shard_index]

    def shard_ends(self):
        return self._ends

    def _locate(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)

        shard_index = bisect_right(self._ends, index)
        cell_index = index - (self._ends[shard_index - 1] if shard_index else 0)
        return index, shard_index, cell_index

    def __getitem__(self, index):
        index, shard_index, cell_index = self._locate(index)
        arrays = self._shard_arrays(shard_index)
        cell = arrays["cells"][cell_index]
        start, stop = arrays["offsets"][cell_index:cell_index + 2]
        indices = arrays["candidate_indices"][start:stop].astype(np.int64)
        features = ((arrays["features"][start:stop] - self._mean) / self._scale).astype(np.float32)
        errors = arrays["rmse"][start:stop].astype(np.float64)
        return self._example(index, shard_index, cell, features, errors, indices)

    def __getitems__(self, indices):
        groups = defaultdict(list)
        for position, index in enumerate(indices):
            index, shard_index, cell_index = self._locate(index)
            groups[shard_index].append((cell_index, position, index))

        examples = [None] * len(indices)
        for shard_index, group in groups.items():
            if len(group) == 1:
                _, position, index = group[0]
                examples[position] = self[index]
                continue
            group.sort()
            local_indices = np.fromiter((cell for cell, _, _ in group), dtype=np.intp)
            arrays = self._shard_arrays(shard_index)
            cells = arrays["cells"][local_indices]
            starts = arrays["offsets"][local_indices].astype(np.intp)
            lengths = arrays["offsets"][local_indices + 1].astype(np.intp) - starts
            offsets = np.r_[0, lengths.cumsum()]
            rows = np.repeat(starts - offsets[:-1], lengths) + np.arange(offsets[-1])
            features = ((arrays["features"][rows] - self._mean) / self._scale).astype(np.float32)
            errors = arrays["rmse"][rows].astype(np.float64, copy=False)
            vertices = arrays["candidate_indices"][rows].astype(np.int64)
            for cell, (_, position, index), start, stop in zip(cells, group, offsets[:-1], offsets[1:]):
                examples[position] = self._example(
                    index, shard_index, cell, features[start:stop], errors[start:stop], vertices[start:stop]
                )
        return examples

    def _example(self, index, shard_index, cell, features, errors, indices):
        oracle_vertex = int(cell["oracle_vertex_index"])
        extreme_vertex = int(cell["extreme_vertex_index"])
        candidate_rows = {vertex: row for row, vertex in enumerate(indices.tolist())}
        mesh_index = int(cell["mesh_index"])
        mesh = self._meshes[mesh_index]
        axis = cell["axis"].decode()
        slice_index = int(cell["slice_index"])
        return {
            "features": torch.from_numpy(features),
            "rmse": torch.from_numpy(errors),
            "candidate_indices": torch.from_numpy(indices),
            "oracle_index": candidate_rows[oracle_vertex],
            "extreme_index": candidate_rows[extreme_vertex],
            "oracle_vertex_index": oracle_vertex,
            "extreme_vertex_index": extreme_vertex,
            "metadata": {
                "dataset_index": index,
                "split": self.split,
                "mesh_index": mesh_index,
                "mesh_path": mesh["path"],
                "shape_id": mesh["shape_id"],
                "source_mesh": mesh["source_mesh"],
                "axis": axis,
                "slice_index": slice_index,
                "source_slice": f"{axis}_{slice_index:02d}.json",
                "cell": (int(cell["column"]), int(cell["row"])),
                "resolution": self.shards[shard_index]["resolution"],
            },
        }

    def mesh_runs(self):
        """Yield (mesh, first global cell index, length) from only the cell metadata."""
        for shard_index, shard in enumerate(self.shards):
            directory = self.root / shard["path"]
            meshes = np.load(directory / "cells.npy", mmap_mode="r", allow_pickle=False)["mesh_index"]
            offset = self._ends[shard_index] - len(meshes)
            boundaries = (np.flatnonzero(meshes[1:] != meshes[:-1]) + 1).tolist()
            starts = [0, *boundaries]
            stops = [*boundaries, len(meshes)]
            for start, stop in zip(starts, stops):
                yield int(meshes[start]), offset + start, stop - start


def collate_grid_cells(examples):
    """Pad to the longest cell in a batch. True mask entries identify valid candidates."""
    lengths = torch.tensor([len(example["features"]) for example in examples])
    features = pad_sequence([example["features"] for example in examples], batch_first=True)
    return {
        "features": features,
        "rmse": pad_sequence([example["rmse"] for example in examples], batch_first=True),
        "candidate_indices": pad_sequence(
            [example["candidate_indices"] for example in examples], batch_first=True, padding_value=-1
        ),
        "valid_mask": torch.arange(features.shape[1]) < lengths[:, None],
        **{
            key: torch.tensor([example[key] for example in examples], dtype=torch.long)
            for key in ("oracle_index", "extreme_index", "oracle_vertex_index", "extreme_vertex_index")
        },
        "metadata": [example["metadata"] for example in examples],
    }


class ShuffledCellSampler(Sampler):
    """Shuffle all cells without replacement using a compact numeric permutation."""

    def __init__(self, dataset, seed):
        self.size = len(dataset)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def __iter__(self):
        dtype = np.uint32 if self.size <= 2**32 else np.uint64
        indices = np.arange(self.size, dtype=dtype)
        self.rng.shuffle(indices)
        return map(int, indices)

    def state_dict(self):
        return self.rng.bit_generator.state

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state


class UniformMeshSampler(Sampler):
    """Draw a mesh uniformly, then draw one of its cells uniformly, with replacement."""

    def __init__(self, dataset, num_samples, seed):
        runs = defaultdict(list)
        for mesh_index, start, length in dataset.mesh_runs():
            runs[mesh_index].append((start, length))

        self.num_samples = num_samples
        self.rng = random.Random(seed)
        self.meshes = [
            (tuple(start for start, _ in spans), tuple(accumulate(length for _, length in spans)))
            for _, spans in sorted(runs.items())
        ]

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        for _ in range(self.num_samples):
            starts, ends = self.rng.choice(self.meshes)
            cell = self.rng.randrange(ends[-1])
            run = bisect_right(ends, cell)
            yield starts[run] + cell - (ends[run - 1] if run else 0)

    def state_dict(self):
        return self.rng.getstate()

    def load_state_dict(self, state):
        self.rng.setstate(state)


class ShardShuffleSampler(ShuffledCellSampler):
    """Shuffle shards and cells without allocating a dataset-wide permutation."""

    def __init__(self, dataset, seed, batch_size):
        super().__init__(dataset, seed)
        ends = dataset.shard_ends()
        self.ranges = [(start, stop) for start, stop in zip([0, *ends], ends) if start < stop]
        self.chunk_size = max(1, batch_size // 4)

    def __iter__(self):
        dtype = np.uint32 if self.size <= 2**32 else np.uint64
        for group in batched(self.rng.permutation(len(self.ranges)), 4):
            streams = []
            for shard_index in group:
                indices = np.arange(*self.ranges[shard_index], dtype=dtype)
                self.rng.shuffle(indices)
                streams.append(batched(map(int, indices), self.chunk_size))
            for blocks in zip_longest(*streams, fillvalue=()):
                for block in blocks:
                    yield from block


class GridCellSubset(Subset):
    @property
    def feature_names(self):
        return self.dataset.feature_names

    def shard_ends(self):
        return [bisect_left(self.indices, end) for end in self.dataset.shard_ends()]

    def mesh_runs(self):
        """Map the base dataset's runs into the sorted subset's index space."""
        first = 0
        for mesh, start, count in self.dataset.mesh_runs():
            stop = bisect_left(self.indices, start + count, lo=first)
            if stop > first:
                yield mesh, first, stop - first
            first = stop


def make_dataloader(root, split, *, batch_size=64, num_workers=0, sampling=None, seed=42,
                    samples_per_epoch=None, resolutions=None, shard_cache_size=32, pin_memory=False,
                    subset_size=None):
    """Build a shuffled or mesh-uniform training loader, or a sequential evaluation loader."""
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers cannot be negative")
    if sampling is None:
        sampling = "shuffle" if split == "train" else "sequential"
    if sampling not in ("shuffle", "shard_shuffle", "uniform_mesh", "sequential"):
        raise ValueError(f"Unknown sampling mode: {sampling}")
    if split != "train" and sampling != "sequential":
        raise ValueError("Validation and test loaders must use sequential sampling")
    if samples_per_epoch is not None and (sampling != "uniform_mesh" or samples_per_epoch < 1):
        raise ValueError("samples_per_epoch must be positive and is only used with uniform_mesh")
    if subset_size is not None and subset_size < 1:
        raise ValueError("subset_size must be positive")

    dataset = GridCellDataset(root, split, resolutions=resolutions, shard_cache_size=shard_cache_size)
    if not len(dataset):
        raise ValueError(f"No prepared cells for split {split!r} with the selected resolutions")
    if subset_size is not None and subset_size < len(dataset):
        indices = sorted(random.Random(seed).sample(range(len(dataset)), subset_size))
        dataset = GridCellSubset(dataset, indices)
    sampler = None
    if sampling == "shuffle":
        sampler = ShuffledCellSampler(dataset, seed)
    elif sampling == "shard_shuffle":
        sampler = ShardShuffleSampler(dataset, seed, batch_size)
    elif sampling == "uniform_mesh":
        sampler = UniformMeshSampler(dataset, samples_per_epoch or len(dataset), seed)

    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
        collate_fn=collate_grid_cells, generator=torch.Generator().manual_seed(seed),
        pin_memory=pin_memory, persistent_workers=num_workers > 0,
    )
