import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.dataloader import make_dataloader
from src.ml.model import CandidateMLP
from src.ml.training import log_epoch, run_epoch, save_checkpoint


DEFAULTS = {
    "dataset_dir": str(ROOT / "data" / "ml_dataset"),
    "checkpoint_dir": str(ROOT / "checkpoints" / "candidate_mlp"),
    "log_dir": None,
    "device": "auto",
    "learning_rate": 0.001,
    "batch_size": 2048,
    "max_epochs": 30,
    "patience": 5,
    "seed": 42,
    "resolutions": [16, 32, 64, 128],
    "objective": "classification",
    "regression_loss": "mse",
    "huber_delta": 1.0,
    "sampling": "shard_shuffle",
    "num_workers": 4,
    "subset_size": None,
    "validation_subset_size": None,
    "max_steps_per_epoch": None,
    "samples_per_epoch": None,
}
RESUME_OPTIONS = {"checkpoint_dir", "log_dir", "device", "max_epochs", "patience", "num_workers", "sampling"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and validate the shared candidate MLP",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--dataset-dir")
    parser.add_argument("--checkpoint-dir", help="Output directory for best.pt and latest.pt")
    parser.add_argument("--log-dir", help="TensorBoard log directory (default: tensorboard/ under checkpoint directory)")
    parser.add_argument("--resume", type=Path, help="Resume from an epoch checkpoint, usually latest.pt")
    parser.add_argument("--device", help="PyTorch device (default: CUDA if available, otherwise CPU)")
    parser.add_argument("--learning-rate", type=float, help="Adam learning rate (default: 0.001)")
    parser.add_argument("--batch-size", type=int, help="Cells per batch (default: 512)")
    parser.add_argument("--max-epochs", type=int, help="Maximum total epochs (default: 30)")
    parser.add_argument("--patience", type=int, help="Epochs without validation RMSE improvement (default: 5)")
    parser.add_argument("--seed", type=int, help="Random seed (default: 42)")
    parser.add_argument("--resolutions", nargs="+", type=int, help="Grid sizes (default: 16 32 64 128)")
    parser.add_argument("--objective", choices=("classification", "regression", "error_aware"))
    parser.add_argument("--regression-loss", choices=("mse", "huber"))
    parser.add_argument("--huber-delta", type=float)
    parser.add_argument("--sampling", choices=("shard_shuffle", "shuffle", "uniform_mesh", "sequential"),
                        help="Training sampling strategy (default: shard_shuffle)")
    parser.add_argument("--num-workers", type=int, help="DataLoader worker processes (default: 4)")
    parser.add_argument("--subset-size", type=int, help="Fixed random training subset size in cells")
    parser.add_argument("--validation-subset-size", type=int, help="Fixed random validation subset size in cells")
    parser.add_argument("--max-steps-per-epoch", type=int, help="Maximum training batches per epoch")
    parser.add_argument("--samples-per-epoch", type=int, help="Number of draws when using uniform mesh sampling")
    options = vars(parser.parse_args())
    resume_path = options.pop("resume", None)
    checkpoint = None
    config = DEFAULTS.copy()
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 1:
            parser.error("Unsupported checkpoint format")
        previous = checkpoint["training_config"]
        changed = [name for name, value in options.items()
                   if name not in RESUME_OPTIONS and value != previous[name]]
        if changed:
            parser.error(f"Resume requires the original training settings. Changed: {', '.join(sorted(changed))}")
        config.update(previous)
        if options.get("sampling", previous["sampling"]) != previous["sampling"]:
            config["samples_per_epoch"] = None
    config.update(options)
    if "checkpoint_dir" in options and "log_dir" not in options:
        config["log_dir"] = None
    for name in ("dataset_dir", "checkpoint_dir"):
        config[name] = str(Path(config[name]).resolve())
    config["log_dir"] = str(Path(config["log_dir"] or Path(config["checkpoint_dir"]) / "tensorboard").resolve())
    for name in ("batch_size", "max_epochs", "patience", "subset_size", "validation_subset_size",
                 "max_steps_per_epoch", "samples_per_epoch"):
        if config[name] is not None and config[name] < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if config["seed"] < 0 or config["num_workers"] < 0 or min(config["resolutions"]) < 1:
        parser.error("Seed and worker count must be nonnegative, and resolutions must be positive")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        parser.error("--learning-rate must be finite and positive")
    if config["samples_per_epoch"] is not None and config["sampling"] != "uniform_mesh":
        parser.error("--samples-per-epoch requires --sampling uniform_mesh")
    return config, checkpoint


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type != "cuda":
        return device
    if torch.version.cuda is None:
        raise RuntimeError("This PyTorch build has no CUDA support. Install a CUDA-enabled PyTorch wheel.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check that nvidia-smi can see the GPU in this environment.")
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable. Visible devices: {torch.cuda.device_count()}.")
    return torch.device("cuda", index)


def train(config, checkpoint):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise RuntimeError("TensorBoard is required. Install it with 'uv pip install tensorboard'.") from error

    seed = config["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    device = resolve_device(config["device"])

    resolutions = sorted(set(config["resolutions"]))
    dataset_dir = Path(config["dataset_dir"])
    normalization = json.loads((dataset_dir / "normalization.json").read_text(encoding="utf-8"))
    feature_names = normalization["feature_names"]
    model_config = {
        "num_features": len(feature_names),
        "objective": config["objective"],
        "regression_loss": config["regression_loss"],
        "huber_delta": config["huber_delta"],
    }
    if checkpoint is not None and (
        checkpoint["model_config"] != model_config or checkpoint["feature_names"] != feature_names
        or checkpoint["normalization"] != normalization
    ):
        raise ValueError("Checkpoint model settings or dataset normalization differ")

    loader_options = {
        "batch_size": config["batch_size"], "num_workers": config["num_workers"], "seed": seed,
        "resolutions": resolutions, "pin_memory": device.type == "cuda",
    }
    train_loader = make_dataloader(dataset_dir, "train", sampling=config["sampling"],
                                   subset_size=config["subset_size"],
                                   samples_per_epoch=config["samples_per_epoch"], **loader_options)
    val_loader = make_dataloader(dataset_dir, "validation", subset_size=config["validation_subset_size"],
                                 **loader_options)
    model = CandidateMLP(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    first_epoch, best_error, stale_epochs = 1, math.inf, 0
    best_model = None
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        first_epoch = checkpoint["epoch"] + 1
        best_error, stale_epochs = checkpoint["best_validation_rmse"], checkpoint["stale_epochs"]
        best_model = checkpoint.get("best_model", checkpoint)
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
        if config["sampling"] == checkpoint["training_config"]["sampling"] and checkpoint["sampler_state"] is not None:
            train_loader.sampler.load_state_dict(checkpoint["sampler_state"])

    if first_epoch > config["max_epochs"] or stale_epochs >= config["patience"]:
        print("Checkpoint has already reached the configured epoch or early-stopping limit.")
        return

    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint is None and any((checkpoint_dir / name).exists() for name in ("best.pt", "latest.pt")):
        raise ValueError("Checkpoint directory already contains a run. Use --resume or another --checkpoint-dir.")
    if checkpoint is not None and best_model is not None:
        save_checkpoint(checkpoint_dir / "best.pt", best_model)
    device_name = f"{device} ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else str(device)
    print(f"Device {device_name} · {len(train_loader.dataset):,} training cells · "
          f"{len(val_loader.dataset):,} validation cells · logging to {config['log_dir']}", flush=True)

    purge_step = first_epoch if checkpoint is not None else None
    with SummaryWriter(config["log_dir"], purge_step=purge_step) as writer:
        for epoch in range(first_epoch, config["max_epochs"] + 1):
            training = run_epoch(model, train_loader, device, resolutions, optimizer=optimizer,
                                 max_steps=config["max_steps_per_epoch"])
            validation = run_epoch(model, val_loader, device, resolutions)
            log_epoch(writer, "train", training, epoch)
            log_epoch(writer, "validation", validation, epoch)
            writer.add_scalar("epoch/duration_seconds", training[2] + validation[2], epoch)
            error = validation[0]["selected_rmse"]
            improved = error < best_error
            if improved:
                best_error, stale_epochs = error, 0
            else:
                stale_epochs += 1

            state = {
                "format_version": 1,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "model_config": model_config,
                "feature_names": feature_names,
                "normalization": normalization,
                "training_config": config,
                "resolved_device": str(device),
                "validation_metrics": validation[0],
                "best_validation_rmse": best_error,
                "stale_epochs": stale_epochs,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "sampler_state": train_loader.sampler.state_dict()
                if hasattr(train_loader.sampler, "state_dict") else None,
            }
            if improved:
                save_checkpoint(checkpoint_dir / "best.pt", state)
                best_model = torch.load(checkpoint_dir / "best.pt", map_location="cpu", weights_only=True)
            save_checkpoint(checkpoint_dir / "latest.pt", {**state, "best_model": best_model})
            writer.flush()
            print(f"Epoch {epoch}/{config['max_epochs']} · train loss {training[0]['loss']:.6g} · "
                  f"validation loss {validation[0]['loss']:.6g} · selected RMSE {error:.6g}"
                  f"{' · best' if improved else ''}", flush=True)
            if stale_epochs >= config["patience"]:
                print(f"Early stopping after {stale_epochs} epochs without validation RMSE improvement.")
                break


def main():
    try:
        train(*parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Training failed: {error}")


if __name__ == "__main__":
    main()
