"""Fit linear and nonlinear readouts to the same frozen hard-LUT features."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .beta_bias import angle, bin_metrics, load_trained, plot, window_metrics
from .compare import plot_comparison, print_comparison
from .fixed_probe import N_FEATURES
from .model import SLIM_INDICES
from .probe import FEATURES, split_metrics
from .rounding_check import TRUTH_COLUMNS
from .run import save_checkpoint, split_batches
from .weighted_train import BETA_WINDOW_DEG, acceptance_mse, acceptance_profile, beta_weights, warm_start


METHODS = {"qkeras": "QKeras", "source": "Acceptance-weighted LNN",
           "linear": "Linear probe", "nonlinear": "Nonlinear probe"}


@torch.inference_mode()
def extract_features(backbone, folder, rows, batch_size, device):
    features = np.empty((rows, N_FEATURES), dtype=np.uint8)
    truth = np.empty((rows, len(TRUTH_COLUMNS)), dtype=np.float32)
    seen = 0
    for codes, labels in split_batches(folder, batch_size):
        end = seen + len(labels)
        if end > rows:
            raise ValueError(f"More rows than expected in {folder}")
        output = backbone.features_from_codes(torch.from_numpy(codes).to(device))
        if output.shape != (len(labels), N_FEATURES) or not torch.all((output == 0) | (output == 1)):
            raise ValueError("Expected 140 hard Boolean convolution features per event")
        features[seen:end] = output.to(torch.uint8).cpu().numpy()
        truth[seen:end] = labels
        seen = end
    if not seen or seen != rows:
        raise ValueError(f"Read {seen} rows in {folder}, expected {rows}")
    print(f"Extracted {seen:,} {folder.name} events", flush=True)
    return features, truth


@torch.no_grad()
def fit_linear(features, target, beta_weight):
    # The pseudoinverse accommodates constant and duplicate Boolean features.
    design = F.pad(features.double(), (0, 1), value=1.)
    truth = target.double()
    weighted_design = design * beta_weight.double().unsqueeze(1)
    positions = torch.linalg.pinv(design.T @ design, hermitian=True, rtol=1e-10) @ (design.T @ truth[:, :2])
    beta = torch.linalg.pinv(design.T @ weighted_design, hermitian=True, rtol=1e-10) @ (weighted_design.T @ truth[:, 2:])
    coefficients = torch.cat((positions, beta), dim=1)
    linear = nn.Linear(features.shape[1], target.shape[1], device=features.device)
    linear.weight.copy_(coefficients[:-1].T)
    linear.bias.copy_(coefficients[-1])
    return linear


class NonlinearReadout(nn.Module):
    def __init__(self, linear, hidden):
        super().__init__()
        self.linear = copy.deepcopy(linear)
        device = linear.weight.device
        self.residual = nn.Sequential(nn.Linear(linear.in_features, hidden, device=device), nn.ReLU(),
                                      nn.Linear(hidden, linear.out_features, device=device))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, features):
        return self.linear(features) + self.residual(features)


def fit_nonlinear(linear, train, val, args):
    model = NonlinearReadout(linear, args.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    permute = torch.Generator(device=train[0].device).manual_seed(args.seed)
    with torch.no_grad():
        best_loss = acceptance_mse(model(val[0]), val[1], val[2]).item()
    best_epoch, best_state, history = 0, copy.deepcopy(model.state_dict()), [best_loss]
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(train[0]), device=train[0].device, generator=permute)
        for batch in order.split(args.batch_size):
            features, targets, weights = (tensor[batch] for tensor in train)
            loss = acceptance_mse(model(features), targets, weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_loss = acceptance_mse(model(val[0]), val[1], val[2]).item()
        if not math.isfinite(val_loss):
            raise FloatingPointError(f"Nonfinite nonlinear validation loss at epoch {epoch}")
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"Validation weighted MSE: linear {history[0]:.6f}, nonlinear {best_loss:.6f} (epoch {best_epoch})")
    return model.eval(), best_epoch, history


@torch.inference_mode()
def evaluate_split(features, truth, qkeras_path, heads, split, batch_size, device, center, scale):
    qkeras = pd.read_parquet(qkeras_path, columns=TRUTH_COLUMNS + list(FEATURES))
    if not np.array_equal(qkeras[TRUTH_COLUMNS].to_numpy(), truth):
        raise ValueError(f"QKeras truth rows differ from the prepared {split} data")
    features = torch.from_numpy(features).to(device)
    predictions = {"qkeras": qkeras[list(FEATURES)].to_numpy(dtype=np.float64)}
    normalized = {name: np.empty((len(truth), len(FEATURES)), dtype=np.float64) for name in heads}
    for start in range(0, len(features), batch_size):
        batch = features[start:start + batch_size].float()
        for name, head in heads.items():
            normalized[name][start:start + len(batch)] = head(batch).cpu().numpy()
    predictions.update({name: values * scale + center for name, values in normalized.items()})
    labels = truth[:, SLIM_INDICES].astype(np.float64)
    if not all(np.isfinite(values).all() for values in predictions.values()):
        raise FloatingPointError(f"Nonfinite {split} predictions")
    metrics = {name: split_metrics(values, labels, split) for name, values in predictions.items()}
    beta = angle(labels[:, 2])
    pred_beta = {name: angle(values[:, 2]) for name, values in predictions.items()}
    windows = {name: window_metrics(values - beta, beta) for name, values in pred_beta.items()}
    return metrics, windows, {name: bin_metrics(beta, values) for name, values in pred_beta.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "quantization", "source", "qkeras", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.hidden) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use positive batch size, epochs, hidden width and learning rate")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.wiring = "learnable"
    source, metadata, center, scale, _ = warm_start(args, device)
    source, config = load_trained(source, args.source, "learnable")
    source.requires_grad_(False)
    count = metadata["counts"]
    acceptance = acceptance_profile(args.data / "train", args.batch_size, count["train"])
    if config.get("variant") != "beta_acceptance" or config.get("beta_acceptance") != acceptance:
        raise ValueError("Expected a trained acceptance-weighted 140-feature checkpoint on these data")

    center_tensor = torch.as_tensor(center, device=device, dtype=torch.float32)
    scale_tensor = torch.as_tensor(scale, device=device, dtype=torch.float32)
    datasets = {}
    for split in ("train", "val"):
        features, truth = extract_features(source.backbone, args.data / split, count[split], args.batch_size, device)
        raw = torch.from_numpy(truth[:, SLIM_INDICES]).to(device)
        datasets[split] = (torch.from_numpy(features).to(device, dtype=torch.float32),
                           (raw - center_tensor) / scale_tensor, beta_weights(raw[:, 2], acceptance))
    linear = fit_linear(*datasets["train"]).eval()
    nonlinear, best_epoch, history = fit_nonlinear(linear, datasets["train"], datasets["val"], args)
    del datasets

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"source": str(args.source), "source_seed": config["seed"], "probe_seed": args.seed,
              "features": N_FEATURES, "hidden": args.hidden, "epochs": args.epochs, "lr": args.lr,
              "batch_size": args.batch_size, "beta_acceptance": acceptance, "best_epoch": best_epoch,
              "val_weighted_mse": history, "splits": {}}
    heads = {"source": source.head, "linear": linear, "nonlinear": nonlinear}
    bins = {}
    for split in ("val", "test"):
        if split == "test":
            features, truth = extract_features(source.backbone, args.data / split, count[split], args.batch_size, device)
        metrics, windows, bins[split] = evaluate_split(features, truth, args.qkeras / split / "predictions.parquet",
                                                       heads, split, args.batch_size, device, center, scale)
        report["splits"][split] = {"all": metrics, "beta_window": windows}
        print(f"{split} residuals on {len(truth):,} events")
        print_comparison(list(metrics.values()), list(METHODS.values()))
        if windows["qkeras"]["n"]:
            print(f"{split} true β {BETA_WINDOW_DEG[0]:g}–{BETA_WINDOW_DEG[1]:g}° residuals")
            print_comparison([{"cotB": values} for values in windows.values()], list(METHODS.values()))
        plot_comparison(list(metrics.values()), list(METHODS.values()), args.out / f"{split}_comparison.png")
    plot(bins, 100, args.out, methods=METHODS)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_checkpoint({"linear": {k: v.cpu() for k, v in linear.state_dict().items()},
                     "nonlinear": {k: v.cpu() for k, v in nonlinear.state_dict().items()},
                     "hidden": args.hidden, "label_center": center.tolist(), "label_scale": scale.tolist()},
                    args.out / "readouts.pt")


if __name__ == "__main__":
    main()
