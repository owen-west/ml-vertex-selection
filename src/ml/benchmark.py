"""Single-cell CPU reconstruction timings on held-out geometry."""

import numpy as np
import torch

from src.ml.dataloader import make_dataloader
from src.ml.evaluation import load_model, source_cells
from src.ml.features import extract_features, get_candidate_indices
from src.preprocessing.oracle import reconstruct_segments, score_cell


def benchmark_inputs(checkpoint, dataset_dir, oracle_dir, *, cells=128, resolutions=None, seed=42):
    model, state = load_model(checkpoint, dataset_dir, "cpu")
    mean = np.asarray(state["normalization"]["mean"])
    scale = np.asarray(state["normalization"]["scale"])
    rng = np.random.default_rng(seed)
    loader = make_dataloader(dataset_dir, "test", subset_size=cells, resolutions=resolutions, seed=seed)
    entries = ((batch_metadata,) for batch in loader for batch_metadata in batch["metadata"])
    samples = [sample for _, sample in source_cells(entries, oracle_dir)]

    def through_vertex(sample, index):
        return reconstruct_segments(np.asarray(sample["intersection_points"]), sample["vertices"][index])

    def learned(sample):
        features, indices = extract_features(sample)
        normalized = torch.from_numpy(((features - mean) / scale).astype(np.float32)[None, ...])
        mask = torch.ones(normalized.shape[:2], dtype=torch.bool)
        row = model.predict(normalized, mask).item()
        return through_vertex(sample, indices[row])

    def extreme(sample):
        candidates = get_candidate_indices(sample)
        points = np.asarray(sample["vertices"])[candidates]
        entry, exit = np.asarray(sample["intersection_points"])
        chord = exit - entry
        direction = chord / np.linalg.norm(chord)
        relative = points - entry
        distances = np.abs(direction[0] * relative[:, 1] - direction[1] * relative[:, 0]).astype(np.float32)
        return through_vertex(sample, candidates[distances == distances.max()].min())

    def random_vertex(sample):
        return through_vertex(sample, rng.choice(get_candidate_indices(sample)))

    def oracle(sample):
        winner = score_cell(sample)["oracle"]["selected_vertex_index"]
        return through_vertex(sample, winner)

    def chord(sample):
        return np.asarray(sample["intersection_points"])[None, ...]

    methods = {
        "model": learned, "extreme": extreme, "random": random_vertex,
        "oracle": oracle, "boundary_chord": chord,
    }
    return samples, methods
