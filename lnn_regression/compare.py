"""Paper-style summary of residual mean, minimum 68% interval, and mean sigma."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TARGET_NAMES = {"x": "x", "y": "y", "cotA": "α", "cotB": "β"}


def plot_comparison(metrics, labels, out):
    keys = [key for key in TARGET_NAMES if any(key in entry for entry in metrics)]
    fig, axes = plt.subplots(1, len(keys), squeeze=False,
                             figsize=(3.8 * len(keys) + 1.8, max(3, 0.5 * len(metrics) + 1.7)))
    for ax, key in zip(axes[0], keys):
        for i, m in enumerate(metrics):
            if key not in m:
                continue
            entry = m[key]
            lo, hi = entry["interval_68"]
            ax.plot([lo, hi], [i, i], color=f"C{i % 10}", linewidth=4, alpha=0.6)
            ax.scatter(entry["mean"], i, color=f"C{i % 10}", marker="o", s=30)
            if "mean_sigma" in entry:
                sig = entry["mean_sigma"]
                ax.plot([entry["mean"] - sig, entry["mean"] + sig],
                        [i + 0.15, i + 0.15], color=f"C{i % 10}", linewidth=1)
        ax.axvline(0, color="black", linewidth=0.7)
        unit = next(entry[key]["unit"] for entry in metrics if key in entry)
        ax.set(xlabel=f"Residual [{unit}]", title=TARGET_NAMES[key], ylim=(-0.5, len(metrics) - 0.5))
        ax.set_yticks(np.arange(len(metrics)), labels if key == "x" else [])
        ax.invert_yaxis()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def print_comparison(metrics, labels):
    print("Model                        Target      68% width         MAE        Bias")
    for entry, label in zip(metrics, labels, strict=True):
        for key, name in TARGET_NAMES.items():
            if key in entry:
                item = entry[key]
                target = f"{name} [{item['unit']}]"
                print(f"{label:<28} {target:<11} {item['interval_68_width']:9.3f} "
                      f"{item['mae']:11.3f} {item['mean']:+11.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", type=Path, nargs="+", required=True)
    p.add_argument("--labels", nargs="+", help="Display name for each metrics file")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.labels is not None and len(args.labels) != len(args.metrics):
        p.error("Supply one label per metrics file")
    metrics = [json.loads(path.read_text()) for path in args.metrics]
    labels = args.labels
    if labels is None:
        labels = []
        for m in metrics:
            label = f"{m['architecture']} {m['task']} {m.get('projection', 'or')}"
            if "variant" in m:
                label += f" {m['variant']} {m['normalization']}"
            labels.append(label)
    plot_comparison(metrics, labels, args.out)
    print_comparison(metrics, labels)
    print(args.out)


if __name__ == "__main__":
    main()
