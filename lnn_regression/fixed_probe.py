"""Quantize the fitted 140-feature probe and export a multiplier-free RTL head."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torchlogix import Circuit

from .compare import plot_comparison, print_comparison
from .model import CompactChargeCircuitReadout, SLIM_INDICES, charge_sum_projections
from .probe import FEATURES, STAGES, split_metrics
from .run import load_regressor, split_batches


WEIGHT_BITS = (4, 6, 8, 12)
RTL_BITS = 8
N_FEATURES = STAGES["convolution"][0]


def quantize(weights, bias, bits):
    """Use the finest power-of-two scale without clipping the coefficients."""
    max_code = (1 << (bits - 1)) - 1
    peak = np.max(np.abs(weights), axis=1)
    fractional = np.full(len(peak), bits - 1, dtype=np.int64)
    for i in np.flatnonzero(peak):
        fractional[i] = math.floor(math.log2(max_code) - math.log2(float(peak[i])))
    int_weights = np.rint(np.ldexp(weights, fractional[:, None]))
    int_bias = np.rint(np.ldexp(bias, fractional))
    if not np.isfinite(int_weights).all() or not np.isfinite(int_bias).all() or (
            np.abs(int_weights).max() > max_code or np.abs(int_bias).max() >= 2 ** 52):
        raise ValueError(f"Coefficients or bias exceed the {bits}-bit format")
    return integer_format(int_weights.astype(np.int64), int_bias.astype(np.int64), fractional, bits)


def integer_format(int_weights, int_bias, fractional, bits):
    """Package signed integer coefficients and an overflow-safe accumulator width."""
    # Include every intermediate partial sum, even before the bias is added.
    low = np.minimum(int_weights, 0).sum(1) + np.minimum(int_bias, 0)
    high = np.maximum(int_weights, 0).sum(1) + np.maximum(int_bias, 0)
    acc_bits = 1 + max(int(~low.min()).bit_length(), int(high.max()).bit_length())
    return {"coefficient_bits": bits, "fractional_bits": np.asarray(fractional).tolist(),
            "accumulator_bits": acc_bits, "weights": int_weights.tolist(), "bias": int_bias.tolist()}


@torch.inference_mode()
def evaluate(model, folder, n_rows, batch_size, device, weights, bias, formats, center, scale):
    # Match the saved probe's truth precision before converting cot(beta).
    truth = np.empty((n_rows, len(FEATURES)), dtype=np.float32)
    predictions = {name: np.empty(truth.shape, dtype=np.float64) for name in ("float", *formats)}
    int_weights = {name: np.asarray(fmt["weights"], dtype=np.int64).T for name, fmt in formats.items()}
    int_bias = {name: np.asarray(fmt["bias"], dtype=np.int64) for name, fmt in formats.items()}
    seen = 0
    for codes, labels in split_batches(folder, batch_size):
        end = seen + len(labels)
        if end > n_rows:
            raise ValueError(f"More rows than expected in {folder}")
        features = model.features_from_codes(torch.from_numpy(codes).to(device))
        inputs = features.to(torch.uint8).cpu().numpy()
        truth[seen:end] = labels[:, SLIM_INDICES]
        predictions["float"][seen:end] = inputs @ weights.T + bias
        inputs = inputs.astype(np.int64)
        for name, fmt in formats.items():
            scores = inputs @ int_weights[name] + int_bias[name]
            predictions[name][seen:end] = np.ldexp(scores.astype(np.float64),
                                                    -np.asarray(fmt["fractional_bits"]))
        seen = end
    if not seen or seen != n_rows:
        raise ValueError(f"Read {seen} rows in {folder}; expected {n_rows}")
    return {name: split_metrics(pred * scale + center, truth, folder.name)
            for name, pred in predictions.items()}


def weighted_top(input_bits, fmt):
    """Emit signed conditional constants and balanced adder trees."""
    width = fmt["accumulator_bits"]
    features = len(fmt["weights"][0])

    def literal(value):
        return f"{width}'sh{int(value) % (1 << width):x}"

    lines = ["// Each output slice is a signed two's complement accumulator.",
             "// Scales and output order are in ../quantization.json.",
             "module lnn_conv1d_slim_weighted (",
             f"    input wire [{input_bits - 1}:0] projected_bits,",
             f"    output wire [{len(FEATURES) * width - 1}:0] scores_flat",
             ");",
             f"    wire [{features - 1}:0] features;",
             "    circuit u_circuit (.inp(projected_bits), .out(features));"]
    for index, (target, weights, bias) in enumerate(zip(FEATURES, fmt["weights"], fmt["bias"], strict=True)):
        terms = []
        for i, weight in enumerate(weights):
            if weight:
                name = f"{target}_w{i}"
                lines.append(f"    wire signed [{width - 1}:0] {name} = "
                             f"features[{i}] ? {literal(weight)} : {literal(0)};")
                terms.append(name)
        if bias:
            terms.append(literal(bias))
        depth = 0
        while len(terms) > 1:
            next_terms = []
            for i in range(0, len(terms) - 1, 2):
                name = f"{target}_sum{depth}_{i // 2}"
                lines.append(f"    wire signed [{width - 1}:0] {name} = {terms[i]} + {terms[i + 1]};")
                next_terms.append(name)
            if len(terms) % 2:
                next_terms.append(terms[-1])
            terms = next_terms
            depth += 1
        value = terms[0] if terms else literal(0)
        lines.append(f"    assign scores_flat[{index * width} +: {width}] = {value};")
    return "\n".join([*lines, "endmodule", ""])


def export_rtl(model, fmt, out):
    input_bits = 2 * model.frames * 16 * 6
    # Validate the deployed feature order against the features used by the fit.
    # Circuit.from_model switches the model to Boolean export mode in place.
    rng = torch.Generator().manual_seed(42)
    codes = torch.randint(0, 4, (8, model.frames, 16, 16), generator=rng)
    steps = torch.arange(1, 4).view(1, 1, 3, 1, 1)
    bits = (codes.unsqueeze(2) >= steps).flatten(1, 2)
    projected = torch.cat(charge_sum_projections(bits, model.frames), dim=1)
    with torch.no_grad():
        expected = model.features_from_codes(codes).bool()
    if np.shape(fmt["weights"]) != (len(FEATURES), expected.shape[1]):
        raise ValueError("Readout coefficients must match the convolution feature width")
    core = CompactChargeCircuitReadout(model, features_only=True)
    circuit = Circuit.from_model(core, input_shape=(input_bits,))
    circuit.simplify()
    if len(circuit.outputs) != expected.shape[1] or circuit.sum_nodes:
        raise RuntimeError("Expected one Boolean circuit output per convolution feature")
    if not torch.equal(circuit(projected).bool(), expected):
        raise RuntimeError("Exported convolution features differ from hard LUT inference")

    out.mkdir(parents=True, exist_ok=True)
    circuit.write_verilog_code(str(out / "conv_features.v"))
    (out / "weighted_top.sv").write_text(weighted_top(input_bits, fmt))
    return {"coefficient_bits": fmt["coefficient_bits"], "external_input_bits": input_bits,
            "output_bits": len(FEATURES) * fmt["accumulator_bits"],
            "feature_bits": expected.shape[1],
            "frontend_gate_count": len(circuit.gates)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    device = torch.device(args.device)
    model, checkpoint = load_regressor(args.checkpoint, args.data, device)
    if (model.architecture, model.task, model.projection, model.frames, model.readout_bits,
            model.hidden_width) != ("conv1d", "slim", "charge_sum", 2, 64, 16):
        raise ValueError("Expected the original Conv1D Slim checkpoint")
    metadata = json.loads((args.data / "metadata.json").read_text())
    report = json.loads(args.probe_report.read_text())
    center = np.asarray(checkpoint["label_center"])[list(SLIM_INDICES)]
    scale = np.asarray(checkpoint["label_scale"])[list(SLIM_INDICES)]
    if (metadata != checkpoint["data_metadata"] or checkpoint.get("calibration") is None or
            Path(report["checkpoint"]).resolve() != args.checkpoint.resolve() or
            report["checkpoint_epoch"] != checkpoint["best_epoch"] or
            report["target_order"] != list(FEATURES) or
            report["label_center"] != center.tolist() or report["label_scale"] != scale.tolist() or
            report["train_events"] != metadata["counts"]["train"] or
            report["val_events"] != metadata["counts"]["val"]):
        raise ValueError("Probe report, checkpoint and prepared data must describe the same fit")
    probe = report["probes"]["convolution"]
    weights, bias = np.asarray(probe["weights"], dtype=np.float64), np.asarray(probe["bias"], dtype=np.float64)
    if (weights.shape != (len(FEATURES), N_FEATURES) or bias.shape != (len(FEATURES),) or
            not np.isfinite(weights).all() or not np.isfinite(bias).all()):
        raise ValueError("Invalid fitted convolution readout coefficients")
    formats = {f"q{bits}": quantize(weights, bias, bits) for bits in WEIGHT_BITS}
    labels = ["Float probe", *[f"{bits}-bit coefficients" for bits in WEIGHT_BITS]]
    for split in ("val", "test"):
        metrics = evaluate(model, args.data / split, metadata["counts"][split], args.batch_size,
                           device, weights, bias, formats, center, scale)
        if split == "val":
            for target in FEATURES:
                for key in ("mean", "mae", "interval_68_width"):
                    if not np.isclose(metrics["float"][target][key], probe["metrics"][target][key],
                                      atol=1e-6, rtol=1e-6):
                        raise ValueError(f"Recomputed float probe disagrees on {target} {key}")
        out = args.out / split
        out.mkdir(parents=True, exist_ok=True)
        for name, result in metrics.items():
            (out / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        plot_comparison(list(metrics.values()), labels, out / "comparison.png")
        print(f"Fixed-point probe on {split} ({metadata['counts'][split]:,} events)")
        print_comparison(list(metrics.values()), labels)

    if device.type != "cpu":
        model, _ = load_regressor(args.checkpoint, args.data, torch.device("cpu"))
    rtl = export_rtl(model, formats[f"q{RTL_BITS}"], args.out / "export")
    output = {"checkpoint": str(args.checkpoint), "probe_report": str(args.probe_report),
              "target_order": list(FEATURES), "label_center": center.tolist(), "label_scale": scale.tolist(),
              "formats": formats, "rtl": rtl,
              "decode": "physical = label_center + label_scale * signed_accumulator * 2**(-fractional_bits)",
              "rtl_boundary": "Projected charge bits in, signed normalized accumulators out"}
    (args.out / "quantization.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
