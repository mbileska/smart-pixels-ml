"""Compare beta residuals in common true-angle bins on validation and test."""

import argparse
import copy
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .rounding_check import TRUTH_COLUMNS
from .run import split_batches
from .weighted_train import warm_start


METHODS = {"qkeras": "QKeras", "frozen": "Frozen 8-bit",
           "fixed": "8-bit QAT fixed", "learnable": "8-bit QAT learnable"}
EDGES = np.arange(0., 181., 5.)


def angle(cot):
    return np.degrees(np.arctan2(1., np.asarray(cot, dtype=np.float64)))


def bin_metrics(truth, predicted):
    index = np.searchsorted(EDGES, truth, side="right") - 1
    # The last bin includes the endpoint at 180 degrees.
    index[truth == EDGES[-1]] = len(EDGES) - 2
    if (index < 0).any() or (index >= len(EDGES) - 1).any() or not np.isfinite(predicted).all():
        raise ValueError("Invalid beta predictions or truth")
    residual = predicted - truth
    n_bins = len(EDGES) - 1
    count = np.bincount(index, minlength=n_bins)
    total = np.bincount(index, weights=residual, minlength=n_bins)
    square = np.bincount(index, weights=residual**2, minlength=n_bins)
    absolute = np.bincount(index, weights=np.abs(residual), minlength=n_bins)
    n = np.maximum(count, 1)
    mean, mae = total / n, absolute / n
    stderr = np.sqrt(np.maximum(square - total**2 / n, 0.) / (n * np.maximum(count - 1, 1)))
    mean[count == 0] = mae[count == 0] = np.nan
    stderr[count < 2] = np.nan
    return count, mean, mae, stderr


def load_trained(model, path, wiring):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["config"]["wiring"] != wiring:
        raise ValueError(f"Expected {wiring} wiring in {path}")
    model.load_state_dict(saved["model"])
    return model.eval(), {k: v for k, v in saved["config"].items() if k != "wiring"}


@torch.inference_mode()
def predict_split(models, folder, qkeras, expected_count, batch_size, device, center, scale):
    baseline = pd.read_parquet(qkeras / folder.name / "predictions.parquet", columns=TRUTH_COLUMNS + ["cotB"])
    if len(baseline) != expected_count:
        raise ValueError(f"QKeras predictions have the wrong row count for {folder.name}")
    truth = baseline[TRUTH_COLUMNS].to_numpy()
    results = {name: np.empty(expected_count, dtype=np.float64) for name in models}
    seen = 0
    for codes, labels in split_batches(folder, batch_size):
        end = seen + len(labels)
        if not np.array_equal(labels, truth[seen:end]):
            raise ValueError(f"QKeras truth rows disagree with prepared {folder.name} shards")
        batch = torch.from_numpy(codes).to(device)
        for name, model in models.items():
            cot = model(batch)[:, 2].cpu().numpy().astype(np.float64)
            results[name][seen:end] = cot * scale[2] + center[2]
        seen = end
    if not seen or seen != expected_count:
        raise ValueError(f"Read {seen} rows in {folder}; expected {expected_count}")
    return angle(truth[:, 3]), {"qkeras": angle(baseline["cotB"].to_numpy()),
                               **{name: angle(cot) for name, cot in results.items()}}


def plot(results, min_events, out):
    fig, axes = plt.subplots(3, 2, figsize=(12, 7.5), sharex=True, sharey="row",
                             layout="constrained", gridspec_kw={"height_ratios": [2, 2, 1]})
    centers = (EDGES[:-1] + EDGES[1:]) / 2
    for col, (split, entries) in enumerate(results.items()):
        axes[0, col].set_title(split.capitalize())
        for i, (name, (n, bias, mae, stderr)) in enumerate(entries.items()):
            keep = n >= min_events
            label, color = METHODS[name], f"C{i}"
            axes[0, col].errorbar(centers, np.where(keep, bias, np.nan),
                                  yerr=np.where(keep, stderr, np.nan), color=color,
                                  label=label, marker=".", markersize=4, linewidth=1)
            axes[1, col].plot(centers, np.where(keep, mae, np.nan), color=color,
                              marker=".", markersize=4, linewidth=1)
        axes[0, col].axhline(0, color="0.4", linewidth=0.8)
        n = entries["qkeras"][0]
        axes[2, col].stairs(n / n.sum(), EDGES, color="0.3")
        axes[2, col].set(xlabel="True β [degrees]", xlim=(0, 180))
    axes[0, 0].set_ylabel("β bias [degrees]")
    axes[1, 0].set_ylabel("β MAE [degrees]")
    axes[2, 0].set_ylabel("Event fraction")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle(f"β residuals versus true angle (5° bins, at least {min_events} events)")
    fig.savefig(out / "beta_bias.png", dpi=180)
    fig.savefig(out / "beta_bias.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "checkpoint", "quantization", "fixed", "learnable", "qkeras", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--min-events", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.min_events < 2 or args.batch_size < 1:
        parser.error("Use at least two events for a plotted bin and a positive batch size")

    device = torch.device(args.device)
    args.wiring = "fixed"
    frozen, metadata, center, scale, _ = warm_start(args, device)
    fixed, fixed_config = load_trained(copy.deepcopy(frozen), args.fixed, "fixed")
    args.wiring = "learnable"
    learned, _, _, _, _ = warm_start(args, device)
    learned, learned_config = load_trained(learned, args.learnable, "learnable")
    if fixed_config != learned_config or fixed_config["seed"] != 42:
        raise ValueError("Expected the paired seed-42 reference checkpoints")
    models = {"frozen": frozen, "fixed": fixed, "learnable": learned}

    results, rows = {}, []
    for split in ("val", "test"):
        truth, predictions = predict_split(models, args.data / split, args.qkeras, metadata["counts"][split],
                                           args.batch_size, device, center, scale)
        results[split] = {name: bin_metrics(truth, prediction) for name, prediction in predictions.items()}
        print(f"{split}: {len(truth):,} matched events, true β mean={truth.mean():.3f}°", flush=True)
        for name, (counts, means, maes, ses) in results[split].items():
            global_residual = predictions[name] - truth
            print(f"  {METHODS[name]}: β bias={global_residual.mean():+.3f}°, "
                  f"MAE={np.abs(global_residual).mean():.3f}°", flush=True)
            for i, (n, mean, mae, se) in enumerate(zip(counts, means, maes, ses, strict=True)):
                rows.append({"split": split, "model": name, "low_deg": EDGES[i], "high_deg": EDGES[i + 1],
                             "n": int(n), "bias_deg": mean if n else "", "mae_deg": mae if n else "",
                             "bias_se_deg": se if n > 1 else ""})

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "beta_bins.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(results, args.min_events, args.out)
    print(args.out / "beta_bias.png")


if __name__ == "__main__":
    main()
