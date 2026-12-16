"""Fine-tune the frozen Conv1D probe with a TorchLogix signed readout."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchlogix.layers import LogicConv2d

from .fixed_probe import N_FEATURES, export_rtl, integer_format
from .model import SLIM_INDICES
from .probe import FEATURES, split_metrics
from .run import load_regressor, save_checkpoint, split_batches


AXES = ("proj_x", "proj_y")
VARIANTS = ("base", "beta_acceptance", "beta_y10")
# Approximate the straight-track acceptance of a 16 mm sensor at a 30 mm distance.
BETA_WINDOW_DEG = (75.0, 105.0)
BETA_WINDOW_WEIGHT = 4.0
BETA_COT_LIMIT = math.tan(math.radians(90.0 - BETA_WINDOW_DEG[0]))


class WiderYProjection(nn.Module):
    def __init__(self, original, extra):
        super().__init__()
        self.original = original
        self.extra = extra

    def forward(self, inputs):
        return torch.cat((self.original(inputs), self.extra(inputs)), dim=1)


def learnable_conv_like(conv, device, *, weight_init="residual"):
    return LogicConv2d(
        in_dim=conv.in_dim, channels=conv.channels, num_kernels=conv.num_kernels,
        tree_depth=conv.tree_depth, receptive_field_size=conv.receptive_field_size,
        stride=conv.stride, padding=conv.padding, device=str(device),
        parametrization_kwargs={"forward_sampling": "hard", "weight_init": weight_init},
        connections="learnable", connections_kwargs={"temperature": 1.0},
    ).to(device)


class WeightedConv1D(nn.Module):
    def __init__(self, backbone, fmt, wiring, device, *, variant="base"):
        super().__init__()
        from torchlogix.layers import FixedPointWeightedReduction

        self.backbone = backbone.requires_grad_(False)
        for axis in AXES:
            conv = getattr(backbone, axis)
            if wiring == "learnable":
                candidate = learnable_conv_like(conv, device)
                candidate.tree_weights.load_state_dict(conv.tree_weights.state_dict())
                candidate.connections.initialize_from_fixed(conv.connections)
                if not torch.equal(candidate.connections.resolve_connections(), conv.connections.indices[0]):
                    raise ValueError(f"Learnable {axis} did not preserve the original hard wiring")
                conv = candidate
                setattr(backbone, axis, conv)
            conv.requires_grad_(True)

        self.head = FixedPointWeightedReduction(N_FEATURES, len(FEATURES), weight_bits=8,
                                               fractional_bits=fmt["fractional_bits"], device=str(device))
        expected = tuple(torch.as_tensor(fmt[key], dtype=torch.int64, device=device)
                         for key in ("weights", "bias", "fractional_bits"))
        weights, bias, frac = expected
        with torch.no_grad():
            self.head.weight.copy_(torch.ldexp(weights.float(), -frac[:, None]))
            self.head.bias.copy_(torch.ldexp(bias.float(), -frac))
        for actual, wanted in zip(self.head.integer_parameters(), expected, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

        self.extra_beta = None
        if variant == "beta_y10":
            if wiring != "learnable":
                raise ValueError("The expanded y branch requires learnable wiring")
            existing_y = backbone.proj_y
            extra_y = learnable_conv_like(existing_y, device, weight_init="random")
            backbone.proj_y = WiderYProjection(existing_y, extra_y)
            self.extra_beta = FixedPointWeightedReduction(
                extra_y.num_kernels * extra_y.n_kernel_positions, 1, weight_bits=8,
                fractional_bits=fmt["fractional_bits"][2:], device=str(device),
            )
            with torch.no_grad():
                self.extra_beta.weight.zero_()
                self.extra_beta.bias.zero_()
            self.extra_beta.bias.requires_grad_(False)

    def forward(self, codes):
        features = self.backbone.features_from_codes(codes)
        if self.extra_beta is None:
            return self.head(features)
        base = self.head(features[:, :N_FEATURES])
        beta = base[:, 2:] + self.extra_beta(features[:, N_FEATURES:])
        return torch.cat((base[:, :2], beta), dim=1)

    def integer_parameters(self):
        weights, bias, frac = self.head.integer_parameters()
        if self.extra_beta is not None:
            extra, extra_bias, extra_frac = self.extra_beta.integer_parameters()
            torch.testing.assert_close(extra_frac, frac[2:])
            torch.testing.assert_close(extra_bias, torch.zeros_like(extra_bias))
            weights = torch.cat((weights, F.pad(extra, (0, 0, 2, 0))), dim=1)
        return weights, bias, frac


def warm_start(args, device, *, variant="base"):
    backbone, checkpoint = load_regressor(args.checkpoint, args.data, device)
    if (backbone.architecture, backbone.task, backbone.frames, backbone.projection,
            backbone.hidden_width, backbone.readout_bits) != ("conv1d", "slim", 2, "charge_sum", 16, 64):
        raise ValueError("Expected the original 16-wire Conv1D Slim checkpoint")
    metadata = json.loads((args.data / "metadata.json").read_text())
    report = json.loads(args.quantization.read_text())
    center = np.asarray(checkpoint["label_center"], dtype=np.float64)[list(SLIM_INDICES)]
    scale = np.asarray(checkpoint["label_scale"], dtype=np.float64)[list(SLIM_INDICES)]
    if (checkpoint.get("calibration") is None or checkpoint["data_metadata"] != metadata or
            Path(report["checkpoint"]).resolve() != args.checkpoint.resolve() or
            report["target_order"] != list(FEATURES) or report["label_center"] != center.tolist() or
            report["label_scale"] != scale.tolist()):
        raise ValueError("The checkpoint, prepared data and quantization report must match")
    fmt = report["formats"]["q8"]
    if fmt["coefficient_bits"] != 8 or np.shape(fmt["weights"]) != (len(FEATURES), N_FEATURES):
        raise ValueError("Expected a fitted 8-bit readout on 140 features")
    initial_wires = [getattr(backbone, axis).connections.indices[0].clone() for axis in AXES]
    with torch.no_grad():
        codes, _ = next(split_batches(args.data / "val", 32))
        codes = torch.from_numpy(codes[:32]).to(device)
        features = backbone.features_from_codes(codes)
        # Compute the deployed integer equation on CPU. CUDA int64 matmul is optional.
        scores = features.cpu().numpy().astype(np.int64) @ np.asarray(fmt["weights"]).T + fmt["bias"]
        expected = np.ldexp(scores.astype(np.float64), -np.asarray(fmt["fractional_bits"]))
    model = WeightedConv1D(backbone, fmt, args.wiring, device, variant=variant).to(device).eval()
    with torch.no_grad():
        torch.testing.assert_close(model(codes), torch.as_tensor(expected, device=device, dtype=torch.float32),
                                   rtol=1e-6, atol=1e-6)
    print(f"{args.wiring}: warm start reproduces frozen 8-bit predictions on {len(codes)} events", flush=True)
    return model, metadata, center, scale, initial_wires


def acceptance_profile(folder, batch_size, expected_rows):
    inside = seen = 0
    for _, labels in split_batches(folder, batch_size):
        inside += int((np.abs(labels[:, SLIM_INDICES[-1]]) <= BETA_COT_LIMIT).sum())
        seen += len(labels)
    if seen != expected_rows or not 0 < inside < seen:
        raise ValueError("Expected training events both inside and outside the β acceptance window")
    normalizer = 1 + (BETA_WINDOW_WEIGHT - 1) * inside / seen
    return {"window_deg": list(BETA_WINDOW_DEG), "relative_weight": BETA_WINDOW_WEIGHT,
            "window_events": inside, "train_events": seen, "normalizer": normalizer}


def beta_weights(cot_beta, acceptance):
    return torch.where(cot_beta.abs() <= BETA_COT_LIMIT,
                       acceptance["relative_weight"], 1.0) / acceptance["normalizer"]


def acceptance_mse(prediction, target, beta_weight):
    squared = (prediction - target).square()
    return (squared[:, :2].sum(dim=1) + beta_weight * squared[:, 2]).mean() / 3


def loss_on_batch(model, x, y, center, scale, device, acceptance=None):
    x = torch.from_numpy(x).to(device)
    truth = torch.from_numpy(y[:, SLIM_INDICES]).to(device)
    y = (truth - center) / scale
    pred = model(x)
    if acceptance is None:
        return F.mse_loss(pred, y)
    return acceptance_mse(pred, y, beta_weights(truth[:, 2], acceptance))


@torch.inference_mode()
def evaluate(model, folder, rows, batch_size, center, scale, device):
    model.eval()
    truth = np.empty((rows, len(FEATURES)), dtype=np.float32)
    prediction = np.empty(truth.shape, dtype=np.float64)
    seen = 0
    for x, y in split_batches(folder, batch_size):
        end = seen + len(y)
        if end > rows:
            raise ValueError(f"More rows than expected in {folder}")
        prediction[seen:end] = model(torch.from_numpy(x).to(device)).cpu().numpy()
        truth[seen:end] = y[:, SLIM_INDICES]
        seen = end
    if not seen or seen != rows:
        raise ValueError(f"Read {seen} rows in {folder}; expected {rows}")
    return split_metrics(prediction * scale + center, truth, folder.name)


def changed_wire_fraction(model, initial):
    fractions = {}
    for axis, old in zip(AXES, initial, strict=True):
        conv = getattr(model.backbone, axis)
        if isinstance(conv, WiderYProjection):
            conv = conv.original
        fractions[axis] = float((conv.connections.resolve_connections() != old).any(dim=-1).float().mean())
    return fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--quantization", type=Path, required=True)
    parser.add_argument("--wiring", choices=("fixed", "learnable"), required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="base")
    parser.add_argument("--reference", type=Path, help="Same-seed learnable checkpoint for a paired β trial")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Verify the real warm start and one backward pass")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (not args.check_only and args.out is None) or args.epochs < 1 or args.batch_size < 1 or (
            not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("Use positive epochs, batch size and LR, and set --out for training")
    if args.variant != "base" and args.wiring != "learnable":
        parser.error("The β trials use learnable wiring")
    if args.variant != "base" and args.reference is None:
        parser.error("The β trials require --reference to verify the paired training settings")

    config = {"wiring": args.wiring, "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "quantization_sha256": hashlib.sha256(args.quantization.read_bytes()).hexdigest()}
    if args.reference is not None:
        reference = torch.load(args.reference, map_location="cpu", weights_only=False)
        if reference["config"] != config:
            raise ValueError("Reference and trial must use identical training settings and warm-start files")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, metadata, center, scale, initial_wires = warm_start(args, device, variant=args.variant)
    center_tensor, scale_tensor = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in (center, scale))
    acceptance = None
    if args.variant == "beta_acceptance":
        acceptance = acceptance_profile(args.data / "train", args.batch_size, metadata["counts"]["train"])
        print(f"β acceptance weights: {acceptance}", flush=True)
    if args.check_only:
        x, y = next(split_batches(args.data / "train", 32))
        model.train()
        loss = loss_on_batch(model, x[:32], y[:32], center_tensor, scale_tensor, device, acceptance)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite warm-start loss")
        loss.backward()
        parameters = [param for param in model.parameters() if param.requires_grad]
        if any(param.grad is None or not torch.isfinite(param.grad).all() for param in parameters):
            raise RuntimeError("Missing or nonfinite gradient at the real warm start")
        print(f"{args.wiring}: real-data backward pass OK, loss={loss.item():.6f}")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    if args.variant != "base":
        config.update(variant=args.variant, beta_acceptance=acceptance)
    latest_path, best_path = args.out / "latest.pt", args.out / "best.pt"
    optimizer = torch.optim.NAdam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    rows, best_loss, first_epoch = [], math.inf, 1
    if latest_path.exists():
        saved = torch.load(latest_path, map_location=device, weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume settings or warm-start files differ from the existing run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rows, best_loss, first_epoch = saved["history"], saved["best_loss"], saved["epoch"] + 1
        print(f"Resuming from epoch {first_epoch}", flush=True)

    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        total_loss, train_rows = 0., 0
        # Keep seed 42 reproducible and avoid reusing its epoch orders in the repeats.
        epoch_seed = args.seed + epoch if args.seed == 42 else np.random.SeedSequence([args.seed, epoch])
        for x, y in split_batches(args.data / "train", args.batch_size, shuffle=True, seed=epoch_seed):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_on_batch(model, x, y, center_tensor, scale_tensor, device, acceptance)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            train_rows += len(y)
        model.eval()
        val_sum, val_rows = 0., 0
        # Use the same unweighted checkpoint selection as the paired control.
        with torch.no_grad():
            for x, y in split_batches(args.data / "val", args.batch_size):
                val_sum += loss_on_batch(model, x, y, center_tensor, scale_tensor, device).item() * len(y)
                val_rows += len(y)
        train_loss, val_loss = total_loss / train_rows, val_sum / val_rows
        if not math.isfinite(val_loss):
            raise FloatingPointError(f"Nonfinite validation loss at epoch {epoch}")
        rows.append((epoch, train_loss, val_loss))
        print(f"epoch={epoch} train={train_loss:.6f} val={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint({"model": model.state_dict(), "epoch": epoch, "best_loss": best_loss,
                             "config": config}, best_path)
        save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                         "history": rows, "best_loss": best_loss, "config": config}, latest_path)

    with (args.out / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_loss", "val_loss"))
        writer.writerows(rows)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    report = {"architecture": "weighted_conv1d", "task": "slim", "projection": "charge_sum",
              "wiring": args.wiring, "seed": args.seed,
              "best_epoch": best["epoch"], "best_val_loss": best["best_loss"]}
    if args.variant != "base":
        report["experiment"] = args.variant
    if acceptance is not None:
        report["beta_acceptance"] = acceptance
    if args.wiring == "learnable":
        report["changed_leaf_fraction"] = changed_wire_fraction(model, initial_wires)
        print(f"Changed convolution leaf fractions: {report['changed_leaf_fraction']}", flush=True)
    for split in ("val", "test"):
        metrics = evaluate(model, args.data / split, metadata["counts"][split], args.batch_size, center, scale, device)
        out = args.out / split
        out.mkdir(exist_ok=True)
        (out / "metrics.json").write_text(json.dumps({**report, **metrics}, indent=2, allow_nan=False) + "\n")

    weights, bias, frac = (t.detach().cpu().numpy() for t in model.integer_parameters())
    fmt = integer_format(weights, bias, frac, 8)
    if device.type != "cpu":
        model, _, _, _, _ = warm_start(args, torch.device("cpu"), variant=args.variant)
        model.load_state_dict(best["model"])
    rtl = export_rtl(model.backbone.eval(), fmt, args.out / "export")
    (args.out / "quantization.json").write_text(json.dumps({**report, "formats": {"q8": fmt}, "rtl": rtl,
        "target_order": list(FEATURES), "label_center": center.tolist(), "label_scale": scale.tolist(),
        "decode": "physical = label_center + label_scale * signed_accumulator * 2**(-fractional_bits)",
        "rtl_boundary": "Projected charge bits in, signed normalized accumulators out"},
        indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
