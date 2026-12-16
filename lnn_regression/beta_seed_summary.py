"""Compare acceptance-weighted runs with their matched learnable references."""

import argparse
from collections import defaultdict
import copy
import csv
import json
from pathlib import Path
import statistics

import torch

from .beta_bias import load_trained, predict_split, window_metrics
from .weighted_seed_summary import METRICS, TARGETS
from .weighted_train import BETA_WINDOW_DEG, warm_start


SEEDS = (42, 43, 44)


def paired_runs(runs):
    stem = "conv1d_slim_weighted_qat_learnable"
    for seed in SEEDS:
        reference = runs / (stem if seed == 42 else f"{stem}_s{seed}")
        yield seed, reference, reference.with_name(f"{reference.name}_beta_acceptance")


def paired_rows(groups, split, seed, target, scope, reference, weighted):
    for metric in METRICS:
        key = "mean" if metric == "absolute_bias" else metric
        before, after = reference[key], weighted[key]
        if metric == "absolute_bias":
            before, after = abs(before), abs(after)
        groups[split, scope, target, metric].append({
            "split": split, "scope": scope, "target": target, "metric": metric, "seed": seed,
            "unit": reference["unit"], "reference": before, "weighted": after, "delta": after - before,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "runs", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size")

    device = torch.device(args.device)
    args.checkpoint = args.runs / "conv1d_slim_charge_sum/best.pt"
    args.quantization = args.runs / "conv1d_slim_fixed_probe/quantization.json"
    args.wiring = "learnable"
    initial, metadata, center, scale, _ = warm_start(args, device)
    pairs = list(paired_runs(args.runs))
    shas = {(path / "torchlogix.sha").read_text().strip() for _, *paths in pairs for path in paths}
    if len(shas) != 1 or not next(iter(shas)):
        raise ValueError("The paired runs must use the same TorchLogix revision")

    models = {}
    for seed, reference, weighted in pairs:
        models[seed, "reference"], base = load_trained(copy.deepcopy(initial), reference / "best.pt", "learnable")
        models[seed, "weighted"], trial = load_trained(copy.deepcopy(initial), weighted / "best.pt", "learnable")
        variant = trial.pop("variant", None)
        profile = trial.pop("beta_acceptance", None)
        if base["seed"] != seed or trial != base or variant != "beta_acceptance" or not profile:
            raise ValueError(f"Run settings do not match for seed {seed}")

    qkeras = args.runs / "reference_conv1d_slim_qkeras_centered"
    low, high = BETA_WINDOW_DEG
    window_label = f"{low:g}–{high:g}°"
    groups = defaultdict(list)
    for split in ("val", "test"):
        n = metadata["counts"][split]
        truth, predictions = predict_split(models, args.data / split, qkeras, n,
                                           args.batch_size, device, center, scale)
        for seed, reference, weighted in pairs:
            before = json.loads((reference / split / "metrics.json").read_text())
            after = json.loads((weighted / split / "metrics.json").read_text())
            if (before.get("seed", 42), after.get("seed", 42), before["n"], after["n"]) != (seed, seed, n, n):
                raise ValueError(f"Mismatched {split} metrics for seed {seed}")
            for target in TARGETS:
                paired_rows(groups, split, seed, target, "all", before[target], after[target])
            before_window = window_metrics(predictions[seed, "reference"] - truth, truth)
            after_window = window_metrics(predictions[seed, "weighted"] - truth, truth)
            if before_window["n"]:
                paired_rows(groups, split, seed, "cotB", window_label, before_window, after_window)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = [row for pair in groups.values() for row in pair]
    with (args.out / "paired_seeds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    print("Paired changes (acceptance weighted minus reference)")
    print("Split Scope   Target Metric                Reference Weighted     Delta   Delta SD   Wins")
    for (split, scope, target, metric), pair in groups.items():
        delta = [row["delta"] for row in pair]
        row = {"split": split, "scope": scope, "target": target, "metric": metric, "unit": pair[0]["unit"],
               "reference_mean": statistics.mean(r["reference"] for r in pair),
               "weighted_mean": statistics.mean(r["weighted"] for r in pair),
               "delta_mean": statistics.mean(delta), "delta_sd": statistics.stdev(delta),
               "weighted_better": sum(d < 0 for d in delta), "pairs": len(delta)}
        summary.append(row)
        print(f"{split:<5} {scope:<7} {target:<6} {metric:<20} {row['reference_mean']:9.3f} "
              f"{row['weighted_mean']:8.3f} {row['delta_mean']:+9.3f} {row['delta_sd']:10.3f} "
              f"{row['weighted_better']}/{row['pairs']}")
    report = {"seeds": SEEDS, "window_deg": BETA_WINDOW_DEG, "torchlogix": shas.pop(), "summary": summary}
    (args.out / "seed_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
