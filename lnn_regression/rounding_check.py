"""Measure the effect of the LNN's output grid on saved QKeras predictions."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .reference_baseline import minimum_interval_68


FEATURES = {"x": 0, "y": 1, "cotB": 3}
TRUTH_COLUMNS = ["xtrue", "ytrue", "cotAtrue", "cotBtrue"]
LABELS = {"x": "x", "y": "y", "cotB": "β"}
METHODS = {"qkeras": "QKeras", "qkeras_rounded": "QKeras on LNN grid", "lnn": "Trained LNN"}


def output_grids(readout):
    bounds = readout["normalized_group_sum_bounds"]["mean"]
    scales = readout["label_scale"]
    centers = readout["label_center"]
    # Use the original GroupSum, before circuit simplification folds constant
    # gates into the offset. The label arrays retain the cot-alpha slot.
    groups = dict(zip(readout["feature_names"], readout["group_sum_tau_beta"], strict=True))
    grids = {}
    for feature, index in FEATURES.items():
        low, high = bounds[index]
        tau, offset = groups[feature]["tau"], groups[feature]["beta"]
        scale, center = scales[index], centers[index]
        if not np.isfinite([low, high, tau, offset, center, scale]).all() or (
            low >= high or tau <= 0 or scale <= 0
        ):
            raise ValueError(f"Invalid readout parameters for {feature}")
        span_counts = (high - low) * tau
        gates = round(span_counts)
        if (not np.isclose(span_counts, gates, rtol=0, atol=1e-6) or gates < 1 or
                not np.isclose(offset / tau, low, rtol=0, atol=1e-6)):
            raise ValueError(f"Exported GroupSum does not match calibrated bounds for {feature}")
        step = scale / tau
        first = center + scale * offset / tau
        grids[feature] = {"gates": gates, "levels": gates + 1, "min": first,
                          "max": first + gates * step, "step": step,
                          "unit": "cot(beta)" if feature == "cotB" else "um"}
    return grids


def residual_metrics(prediction, truth, feature):
    if feature == "cotB":
        prediction = np.degrees(np.arctan2(1.0, prediction))
        truth = np.degrees(np.arctan2(1.0, truth))
    residual = prediction - truth
    lo, hi = minimum_interval_68(residual)
    return {"mean": float(residual.mean()), "std": float(residual.std()),
            "mae": float(np.abs(residual).mean()), "interval_68": [lo, hi],
            "interval_68_width": hi - lo, "unit": "deg" if feature == "cotB" else "um"}


def compare_predictions(baseline, lnn, grids):
    if not len(baseline) or len(baseline) != len(lnn):
        raise ValueError("Both prediction files must contain the same nonzero number of events")
    baseline = baseline.to_numpy(dtype=np.float64)
    lnn = lnn.to_numpy(dtype=np.float64)
    if not np.isfinite(baseline).all() or not np.isfinite(lnn).all():
        raise ValueError("Prediction files contain nonfinite values")
    n_truth = len(TRUTH_COLUMNS)
    if not np.array_equal(baseline[:, :n_truth], lnn[:, :n_truth]):
        raise ValueError("QKeras and LNN prediction files differ in truth rows or event order")

    results = {}
    for column, (feature, index) in enumerate(FEATURES.items(), start=n_truth):
        grid = grids[feature]
        qkeras_pred, lnn_pred = baseline[:, column], lnn[:, column]
        truth = baseline[:, index]
        lnn_counts = (lnn_pred - grid["min"]) / grid["step"]
        nearest = np.clip(np.rint(lnn_counts), 0, grid["gates"])
        if not np.allclose(lnn_counts, nearest, rtol=0, atol=1e-4):
            raise ValueError(f"Saved LNN predictions for {feature} do not match the exported grid")

        counts = np.rint(np.clip((qkeras_pred - grid["min"]) / grid["step"], 0, grid["gates"]))
        rounded = grid["min"] + grid["step"] * counts
        metrics = {name: residual_metrics(prediction, truth, feature) for name, prediction in (
            ("qkeras", qkeras_pred), ("qkeras_rounded", rounded), ("lnn", lnn_pred))}
        before = metrics["qkeras"]["interval_68_width"]
        delta = metrics["qkeras_rounded"]["interval_68_width"] - before
        outside = (qkeras_pred < grid["min"]) | (qkeras_pred > grid["max"])
        results[feature] = {
            "grid": grid, **metrics,
            "rounding_width_delta": delta,
            "rounding_width_change_pct": 100 * delta / before if before else None,
            "qkeras_predictions_outside_grid_fraction": float(outside.mean()),
            "lnn_levels_used": int(np.unique(nearest).size),
        }
    return results


def plot_intervals(results, path):
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(11, 2.8), layout="constrained")
    for i, (ax, (feature, result)) in enumerate(zip(axes, results.items())):
        for row, method in enumerate(METHODS):
            metrics = result[method]
            lo, hi = metrics["interval_68"]
            ax.hlines(row, lo, hi, color=f"C{row}", linewidth=3)
            ax.plot(metrics["mean"], row, "o", color=f"C{row}", markersize=5)
        ax.axvline(0, color="0.6", linewidth=0.8)
        unit = "°" if feature == "cotB" else "µm"
        ax.set(xlabel=f"{LABELS[feature]} residual [{unit}]", ylim=(2.5, -0.5))
        ax.set_yticks(list(range(len(METHODS))), labels=list(METHODS.values()) if i == 0 else [])
    fig.suptitle("Test residuals: mean and shortest 68% interval")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="QKeras Slim run directory")
    parser.add_argument("--lnn", type=Path, required=True, help="LNN Slim run directory")
    parser.add_argument("--out", type=Path, required=True, help="Directory for metrics and plot")
    args = parser.parse_args()

    baseline_path = args.baseline / "test" / "predictions.parquet"
    lnn_path = args.lnn / "test" / "predictions.parquet"
    readout_path = args.lnn / "export" / "readout.json"
    grids = output_grids(json.loads(readout_path.read_text()))
    columns = TRUTH_COLUMNS + list(FEATURES)
    baseline = pd.read_parquet(baseline_path, columns=columns)
    lnn = pd.read_parquet(lnn_path, columns=columns)
    results = compare_predictions(baseline, lnn, grids)
    report = {"n": len(baseline), "split": "test", "baseline_predictions": str(baseline_path),
              "lnn_predictions": str(lnn_path), "readout": str(readout_path), "features": results}

    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.json"
    plot_path = args.out / "rounding_comparison.png"
    metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_intervals(results, plot_path)

    print(f"Matched test events: {len(baseline):,}")
    print("Shortest 68% residual widths")
    print(f"{'Target':<9} {'QKeras':>10} {'Rounded':>10} {'Change':>10} {'LNN':>10} {'Clipped':>10}")
    for feature, result in results.items():
        before, rounded, lnn = (result[method]["interval_68_width"] for method in METHODS)
        change = result["rounding_width_change_pct"]
        change_text = f"{change:+.1f}%" if change is not None else "n/a"
        clipped = result["qkeras_predictions_outside_grid_fraction"]
        target = f"{LABELS[feature]} [{result['lnn']['unit']}]"
        print(f"{target:<9} {before:10.3f} {rounded:10.3f} {change_text:>10} {lnn:10.3f} {clipped:10.2%}")
    print(metrics_path)
    print(plot_path)


if __name__ == "__main__":
    main()
