"""Fit linear readouts to three stages of a frozen Conv1D Slim model."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .compare import plot_comparison, print_comparison
from .model import SLIM_INDICES
from .rounding_check import residual_metrics
from .run import load_regressor, split_batches


FEATURES = ("x", "y", "cotB")
STAGES = {"convolution": (140, "140 convolution features"),
          "hidden": (16, "16 hidden wires"),
          "output_gates": (192, "64 output gates per target")}


@torch.inference_mode()
def extract(model, folder, batch_size, device, expected_rows, include_predictions=False):
    # These are hard LUT outputs. Keep the train and validation matrices as bytes.
    activations = {name: np.empty((expected_rows, width), dtype=np.uint8)
                   for name, (width, _) in STAGES.items()}
    labels = np.empty((expected_rows, 3), dtype=np.float32)
    predictions = np.empty_like(labels) if include_predictions else None
    seen = 0
    for codes, truth in split_batches(folder, batch_size):
        stages = model.stage_outputs(torch.from_numpy(codes).to(device))
        end = seen + len(truth)
        if end > expected_rows:
            raise ValueError(f"More rows than expected in {folder}")
        for (name, (width, _)), values in zip(STAGES.items(), stages, strict=True):
            if values.shape != (len(truth), width):
                raise ValueError(f"Unexpected shape for {name}: {tuple(values.shape)}")
            activations[name][seen:end] = values.to(torch.uint8).cpu().numpy()
        labels[seen:end] = truth[:, SLIM_INDICES]
        if include_predictions:
            predictions[seen:end] = model.reduce_output_gates(stages[-1]).cpu().numpy()
        seen = end
    if seen != expected_rows or not seen:
        raise ValueError(f"Read {seen} rows in {folder}; expected {expected_rows}")
    print(f"Extracted {seen:,} {folder.name} events", flush=True)
    return activations, labels, predictions


def fit_ridge(inputs, targets, penalty):
    """Mean squared error with an L2 penalty and an unpenalized intercept."""
    inputs = inputs.astype(np.float64)
    offset = inputs.mean(axis=0)
    inputs -= offset
    target_mean = targets.mean(axis=0)
    gram = inputs.T @ inputs / len(inputs)
    gram.flat[::gram.shape[0] + 1] += penalty
    weights = np.linalg.solve(gram, inputs.T @ (targets - target_mean) / len(inputs))
    return weights, target_mean - offset @ weights


def probe_stage(name, train, val, target, penalty, gates_per_target):
    if name != "output_gates":
        weights, bias = fit_ridge(train, target, penalty)
        return val @ weights + bias, {"weights": weights.T.tolist(), "bias": bias.tolist()}

    # Keep the same inputs per target as GroupSum. A fit that mixes all 192
    # gates would also test extra wiring between target groups.
    predictions, weights, biases = [], [], []
    for index in range(len(FEATURES)):
        columns = slice(index * gates_per_target, (index + 1) * gates_per_target)
        weight, bias = fit_ridge(train[:, columns], target[:, index], penalty)
        predictions.append(val[:, columns] @ weight + bias)
        weights.append(weight.tolist())
        biases.append(float(bias))
    return np.column_stack(predictions), {"weights": weights, "bias": biases}


def split_metrics(prediction, truth, split):
    return {"n": len(truth), "split": split, **{
        key: residual_metrics(prediction[:, index], truth[:, index], key)
        for index, key in enumerate(FEATURES)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not math.isfinite(args.ridge) or args.ridge <= 0 or args.batch_size < 1:
        parser.error("--ridge and --batch-size must be positive")

    device = torch.device(args.device)
    model, checkpoint = load_regressor(args.checkpoint, args.data, device)
    if (model.architecture, model.task, model.projection, model.frames, model.readout_bits) != (
            "conv1d", "slim", "charge_sum", 2, 64) or checkpoint.get("calibration") is None:
        raise ValueError("Probes require the calibrated two-frame Conv1D charge-sum Slim with 64 gates per target")
    metadata = json.loads((args.data / "metadata.json").read_text())
    if metadata != checkpoint["data_metadata"]:
        raise ValueError("Prepared data metadata differs from the data used to train the checkpoint")

    counts = metadata["counts"]
    train, truth_train, _ = extract(model, args.data / "train", args.batch_size, device, counts["train"])
    val, truth_val, control = extract(model, args.data / "val", args.batch_size, device, counts["val"],
                                     include_predictions=True)
    center = np.asarray(checkpoint["label_center"])[list(SLIM_INDICES)]
    scale = np.asarray(checkpoint["label_scale"])[list(SLIM_INDICES)]
    target = (truth_train - center) / scale

    report = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint["best_epoch"],
              "train_events": counts["train"], "val_events": counts["val"],
              "ridge": args.ridge, "target_order": list(FEATURES),
              "label_center": center.tolist(), "label_scale": scale.tolist(),
              "control": split_metrics(control * scale + center, truth_val, "val"), "probes": {}}
    plot_metrics = [report["control"]]
    labels = ["Original GroupSum"]
    for name, (_, label) in STAGES.items():
        prediction, coefficients = probe_stage(name, train[name], val[name], target, args.ridge,
                                               model.readout_bits)
        metrics = split_metrics(prediction * scale + center, truth_val, "val")
        report["probes"][name] = {"metrics": metrics, **coefficients}
        plot_metrics.append(metrics)
        labels.append(label)

    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.json"
    plot_path = args.out / "probe_comparison.png"
    metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_comparison(plot_metrics, labels, plot_path)
    print(f"Validation residuals on {counts['val']:,} events")
    print_comparison(plot_metrics, labels)
    print(metrics_path)
    print(plot_path)


if __name__ == "__main__":
    main()
