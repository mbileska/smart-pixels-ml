"""Package the seed-42 weighted RTL pair with a common registered interface."""

import argparse
import json
import shutil
from pathlib import Path


def registered_top(input_bits, raw_width, common_width):
    lines = ["module weighted_benchmark (",
             "    input wire clk,",
             f"    input wire [{input_bits - 1}:0] projected_bits,",
             f"    output reg [{3 * common_width - 1}:0] scores_flat",
             ");",
             f"    reg [{input_bits - 1}:0] projected_r;",
             f"    wire [{3 * raw_width - 1}:0] scores;",
             "    lnn_conv1d_slim_weighted core (.projected_bits(projected_r), .scores_flat(scores));",
             "    always @(posedge clk) begin",
             "        projected_r <= projected_bits;"]
    for i in range(3):
        raw = f"scores[{i * raw_width} +: {raw_width}]"
        extension = common_width - raw_width
        if extension:
            raw = f"{{{{{extension}{{scores[{(i + 1) * raw_width - 1}]}}}}, {raw}}}"
        lines.append(f"        scores_flat[{i * common_width} +: {common_width}] <= {raw};")
    return "\n".join([*lines, "    end", "endmodule", ""])


def stage(runs, out):
    variants = {name: runs / f"conv1d_slim_weighted_qat_{name}" for name in ("fixed", "learnable")}
    reports = {name: json.loads((path / "quantization.json").read_text()) for name, path in variants.items()}
    shas, interfaces, widths = set(), set(), {}
    for name, report in reports.items():
        fmt, rtl = report["formats"]["q8"], report["rtl"]
        if (report["wiring"] != name or report.get("seed", 42) != 42 or
                fmt["coefficient_bits"] != 8 or rtl["coefficient_bits"] != 8):
            raise ValueError(f"Unexpected seed-42 export for {name}")
        if report["target_order"] != ["x", "y", "cotB"] or rtl["external_input_bits"] != 384:
            raise ValueError(f"Unexpected projected charge or target layout for {name}")
        widths[name] = fmt["accumulator_bits"]
        if widths[name] < 1 or rtl["output_bits"] != 3 * widths[name]:
            raise ValueError(f"Inconsistent accumulator width for {name}")
        interfaces.add((rtl["external_input_bits"], tuple(fmt["fractional_bits"]),
                        tuple(report["label_center"]), tuple(report["label_scale"])))
        shas.add((variants[name] / "torchlogix.sha").read_text().strip())
        for file in ("conv_features.v", "weighted_top.sv"):
            if not (variants[name] / "export" / file).is_file():
                raise FileNotFoundError(variants[name] / "export" / file)
    if len(interfaces) != 1 or len(shas) != 1 or not next(iter(shas)):
        raise ValueError("Expected the same input, output scales and TorchLogix revision")

    input_bits, fractional, center, scale = interfaces.pop()
    common_width = max(widths.values())
    out.mkdir(parents=True, exist_ok=False)
    for name, path in variants.items():
        folder = out / name
        folder.mkdir()
        for file in ("conv_features.v", "weighted_top.sv"):
            shutil.copyfile(path / "export" / file, folder / file)
        (folder / "weighted_benchmark.sv").write_text(registered_top(input_bits, widths[name], common_width))
        shutil.copyfile(path / "quantization.json", folder / "quantization.json")
    for file in ("weighted_vivado.tcl", "run_weighted_vivado.sh"):
        shutil.copyfile(Path(__file__).with_name(file), out / file)
    manifest = {"torchlogix": shas.pop(), "input_bits": input_bits, "output_bits": 3 * common_width,
                "bits_per_output": common_width, "native_accumulator_bits": widths,
                "fractional_bits": fractional, "label_center": center, "label_scale": scale,
                "target_order": ["x", "y", "cotB"], "seed": 42}
    (out / "interface.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage(args.runs, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
