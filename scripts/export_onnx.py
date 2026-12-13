import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.model import CandidateMLP


class CandidateInference(nn.Module):
    def __init__(self, model, normalization):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(normalization["mean"], dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(normalization["scale"], dtype=torch.float64))

    def forward(self, features, valid_mask):
        normalized = ((features - self.mean) / self.scale).to(torch.float32)
        scores = self.model(normalized, valid_mask).masked_fill(~valid_mask, -torch.inf)
        return scores.argmax(dim=1)


def verify_export(path, model, num_features):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = torch.Generator().manual_seed(42)
    for batch, candidates in ((2, 3), (1, 1), (3, 7)):
        features = torch.randn(batch, candidates, num_features, generator=rng)
        mask = torch.ones(batch, candidates, dtype=torch.bool)
        if candidates > 1:
            mask[0, 0] = False
            features[0, 0] = torch.nan
        normalized = ((features - model.mean) / model.scale).to(torch.float32)
        expected = model.model.predict(normalized, mask).numpy()
        actual, = session.run(None, {"features": features.numpy(), "valid_mask": mask.numpy()})
        np.testing.assert_array_equal(actual, expected)


def main():
    parser = argparse.ArgumentParser(description="Export a candidate classifier to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "candidate_mlp" / "best.pt")
    parser.add_argument("--output", type=Path, help="Output file (default: beside the checkpoint with .onnx suffix)")
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_suffix(".onnx")
    if output.exists():
        parser.error(f"Output already exists: {output}")

    try:
        import onnx
        import onnxruntime  # noqa: F401
        import onnxscript  # noqa: F401
    except ImportError:
        parser.exit(1, "Install export dependencies with 'uv pip install onnx onnxscript onnxruntime'.\n")

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["model_config"]
    if config.get("objective", "classification") != "classification":
        parser.error("Only classification checkpoints can be exported")
    num_features = config["num_features"]
    normalization = state["normalization"]
    model = CandidateMLP(num_features)
    model.load_state_dict(state["model_state"])
    inference = CandidateInference(model, normalization).eval()
    batch = torch.export.Dim("batch", min=1)
    candidates = torch.export.Dim("candidates", min=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(
                inference, (torch.zeros(2, 3, num_features), torch.ones(2, 3, dtype=torch.bool)),
                temporary, input_names=["features", "valid_mask"], output_names=["selected_index"],
                dynamo=True, dynamic_shapes=({0: batch, 1: candidates}, {0: batch, 1: candidates}),
                external_data=False,
            )
        graph = onnx.load(temporary)
        onnx.helper.set_model_props(graph, {
            "feature_names": json.dumps(state["feature_names"]),
            "checkpoint_epoch": str(state["epoch"]),
            "input_contract": "Raw float32 features in feature_names order; bool mask with a valid candidate per cell",
            "output_contract": "Zero-based candidate row per cell",
        })
        onnx.save(graph, temporary)
        verify_export(temporary, inference, num_features)
        temporary.replace(output)
    print(f"Exported epoch {state['epoch']} to {output} and verified ONNX Runtime predictions.")


if __name__ == "__main__":
    main()
