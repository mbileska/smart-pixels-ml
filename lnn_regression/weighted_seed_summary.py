"""Summarize paired fixed and learnable wiring repeats across training seeds."""

import argparse
import csv
import json
import statistics
from pathlib import Path


TARGETS = ("x", "y", "cotB")
METRICS = ("interval_68_width", "mae", "absolute_bias")


def read_run(root, wiring, seed, split):
    name = f"conv1d_slim_weighted_qat_{wiring}" + (f"_s{seed}" if seed != 42 else "")
    folder = root / name
    metrics = json.loads((folder / split / "metrics.json").read_text())
    if (metrics["wiring"], metrics.get("seed", 42), metrics["split"]) != (wiring, seed, split):
        raise ValueError(f"Metrics identity differs from run directory: {folder}")
    return metrics, (folder / "torchlogix.sha").read_text().strip()


def summarize(root, seeds):
    rows, wiring_changes = [], {}
    checkpoints = set()
    for split in ("val", "test"):
        counts = set()
        for seed in seeds:
            fixed, fixed_sha = read_run(root, "fixed", seed, split)
            learnable, learnable_sha = read_run(root, "learnable", seed, split)
            checkpoints.update((fixed_sha, learnable_sha))
            counts.update((fixed["n"], learnable["n"]))
            wiring_changes[str(seed)] = learnable["changed_leaf_fraction"]
            for target in TARGETS:
                for metric in METRICS:
                    before, after = fixed[target], learnable[target]
                    key = "mean" if metric == "absolute_bias" else metric
                    a, b = before[key], after[key]
                    if metric == "absolute_bias":
                        a, b = abs(a), abs(b)
                    rows.append({"split": split, "seed": seed, "target": target, "metric": metric,
                                 "unit": before["unit"], "fixed": a, "learnable": b, "delta": b - a})
        if len(counts) != 1 or next(iter(counts)) < 1:
            raise ValueError(f"The runs use different {split} event counts")
    if len(checkpoints) != 1 or not next(iter(checkpoints)):
        raise ValueError("The runs used different TorchLogix revisions")

    summary = []
    for split in ("val", "test"):
        for target in TARGETS:
            for metric in METRICS:
                pair = [r for r in rows if (r["split"], r["target"], r["metric"]) == (split, target, metric)]
                delta = [r["delta"] for r in pair]
                summary.append({"split": split, "target": target, "metric": metric, "unit": pair[0]["unit"],
                                "fixed_mean": statistics.mean(r["fixed"] for r in pair),
                                "learnable_mean": statistics.mean(r["learnable"] for r in pair),
                                "delta_mean": statistics.mean(delta), "delta_std": statistics.stdev(delta),
                                "learnable_better": sum(d < 0 for d in delta), "pairs": len(delta)})
    return rows, {"torchlogix": checkpoints.pop(), "seeds": seeds, "summary": summary,
                  "changed_leaf_fraction": wiring_changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("Supply at least two distinct paired seeds")
    rows, report = summarize(args.runs, args.seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "paired_seeds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "seed_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Paired seeds {args.seeds}; delta is learnable minus fixed")
    print("Split Target Metric                 Fixed Learnable  Mean delta   Delta SD   Wins")
    for row in report["summary"]:
        print(f"{row['split']:<5} {row['target']:<6} {row['metric']:<20} {row['fixed_mean']:7.3f} "
              f"{row['learnable_mean']:9.3f} {row['delta_mean']:+11.3f} {row['delta_std']:10.3f} "
              f"{row['learnable_better']}/{row['pairs']}")
    print(f"Learned leaf fractions by seed: {report['changed_leaf_fraction']}")


if __name__ == "__main__":
    main()
