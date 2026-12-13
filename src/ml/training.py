"""Training, geometric validation metrics, and checkpoint utilities."""

import math
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from tqdm import tqdm


def geometric_metrics(totals):
    loss_sum, loss_weight, cells, correct, selected, extreme, oracle = totals
    if not cells:
        return {}
    gap = extreme - oracle
    return {
        "loss": loss_sum / loss_weight,
        "oracle_accuracy": correct / cells,
        "selected_rmse": selected / cells,
        "extreme_rmse": extreme / cells,
        "oracle_rmse": oracle / cells,
        "improvement_over_extreme_pct": 100 * (extreme - selected) / extreme if extreme > 0 else None,
        "oracle_gap_recovered_pct": 100 * (extreme - selected) / gap if gap > 0 else None,
        "cells": int(cells),
    }


def run_epoch(model, loader, device, resolutions, *, optimizer=None, max_steps=None):
    training = optimizer is not None
    model.train(training)
    bins = {resolution: index for index, resolution in enumerate(resolutions)}
    totals = torch.zeros((len(bins), 7), dtype=torch.float64, device=device)
    start = perf_counter()
    steps = min(len(loader), max_steps) if max_steps is not None else len(loader)
    label = "Train" if training else "Validation"
    with tqdm(islice(loader, steps), total=steps, desc=label, unit="batch", disable=None) as progress:
        for batch in progress:
            features, mask, rmse, oracle, extreme = (
                batch[key].to(device, non_blocking=True)
                for key in ("features", "valid_mask", "rmse", "oracle_index", "extreme_index")
            )
            with torch.set_grad_enabled(training):
                scores = model(features, mask)
                loss_terms, weights = model.loss_terms(scores, mask, oracle_index=oracle, rmse=rmse)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    (loss_terms.sum() / weights.sum()).backward()
                    optimizer.step()

            selected = model.select(scores.detach(), mask)
            rows = torch.stack((
                loss_terms.detach(), weights, torch.ones_like(oracle), selected == oracle,
                rmse.gather(1, selected[:, None]).squeeze(1),
                rmse.gather(1, extreme[:, None]).squeeze(1),
                rmse.gather(1, oracle[:, None]).squeeze(1),
            ), dim=1)
            resolution_indices = torch.tensor(
                [bins[item["resolution"]] for item in batch["metadata"]], device=device,
            )
            totals.index_add_(0, resolution_indices, rows.to(torch.float64))

    global_metrics = geometric_metrics(totals.sum(dim=0).tolist())
    if not global_metrics or any(not math.isfinite(value) for value in global_metrics.values() if value is not None):
        raise ValueError(f"{label} produced no cells or nonfinite metrics")
    elapsed = perf_counter() - start
    by_resolution = {
        resolution: geometric_metrics(totals[index].tolist()) for resolution, index in bins.items()
    }
    return global_metrics, by_resolution, elapsed


def log_epoch(writer, phase, result, epoch):
    overall, by_resolution, elapsed = result
    for prefix, metrics in [(phase, overall), *(
        (f"{phase}/{resolution}x{resolution}", values) for resolution, values in by_resolution.items()
    )]:
        for name, value in metrics.items():
            if value is not None:
                writer.add_scalar(f"{prefix}/{name}", value, epoch)
    writer.add_scalar(f"{phase}/duration_seconds", elapsed, epoch)
    writer.add_scalar(f"{phase}/cells_per_second", overall["cells"] / elapsed, epoch)


def save_checkpoint(path, checkpoint):
    """Publish only complete checkpoint files."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete_on_close=False) as temporary:
        torch.save(checkpoint, temporary)
        temporary.close()
        Path(temporary.name).replace(path)
