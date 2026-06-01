from __future__ import annotations

import json
from pathlib import Path

from fpga_prediction.corpus import render_sdc_clock_constraint, render_xdc_clock_constraint
from fpga_prediction.designs import DesignFamily, DesignSpec, render_verilog


def render_ice40_led_demo(
    spec: DesignSpec,
    *,
    top_module: str = "top",
    led_width: int = 8,
) -> str:
    if led_width < 1:
        raise ValueError("led_width must be at least 1.")

    wrapped = render_verilog(spec)
    output_signal = _wrapped_output_signal(spec)
    return "\n".join(
        [
            wrapped.rstrip(),
            "",
            f"module {top_module} (",
            "    input  wire clk,",
            f"    output wire [{led_width - 1}:0] led",
            ");",
            "",
            "    reg [31:0] counter = 0;",
            "    always @(posedge clk) begin",
            "        counter <= counter + 1'b1;",
            "    end",
            "",
            *_wrapper_wires(spec),
            "",
            *_wrapper_instance(spec),
            "",
            f"    assign led = {output_signal};",
            "endmodule",
            "",
        ]
    )


def write_ice40_led_demo(
    output_dir: str | Path,
    spec: DesignSpec,
    *,
    target_clock_mhz: float,
    top_module: str = "top",
    led_width: int = 8,
) -> Path:
    root = Path(output_dir)
    design_dir = root / top_module
    design_dir.mkdir(parents=True, exist_ok=True)

    rtl_path = design_dir / "design.v"
    rtl_path.write_text(
        render_ice40_led_demo(spec, top_module=top_module, led_width=led_width),
        encoding="utf-8",
    )
    (design_dir / "constraints.xdc").write_text(
        render_xdc_clock_constraint(target_clock_mhz),
        encoding="utf-8",
    )
    (design_dir / "constraints.sdc").write_text(
        render_sdc_clock_constraint(target_clock_mhz),
        encoding="utf-8",
    )
    metadata = spec.metadata() | {
        "design_id": top_module,
        "wrapped_design_id": spec.design_id,
        "target_clock_mhz": target_clock_mhz,
        "board_demo": "ice40_led",
    }
    (design_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest_path = root / "manifest.jsonl"
    manifest_entry = metadata | {
        "rtl_path": rtl_path.relative_to(root).as_posix(),
        "xdc_path": (design_dir / "constraints.xdc").relative_to(root).as_posix(),
        "sdc_path": (design_dir / "constraints.sdc").relative_to(root).as_posix(),
        "metadata_path": (design_dir / "metadata.json").relative_to(root).as_posix(),
    }
    manifest_path.write_text(
        json.dumps(manifest_entry, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def _wrapper_wires(spec: DesignSpec) -> list[str]:
    if spec.family is DesignFamily.ADDER_TREE:
        input_width = (2**spec.stages) * spec.width
        output_width = spec.width + spec.stages
        return [
            f"    wire [{input_width - 1}:0] stimulus = counter;",
            f"    wire [{output_width - 1}:0] observed;",
        ]
    if spec.family is DesignFamily.FIR_FILTER:
        output_width = (2 * spec.width) + (spec.taps or 1).bit_length()
        return [
            f"    wire [{spec.width - 1}:0] stimulus = counter;",
            f"    wire [{output_width - 1}:0] observed;",
        ]
    if spec.family in {
        DesignFamily.PIPELINE_CHAIN,
        DesignFamily.FSM_CONTROLLER,
        DesignFamily.FIFO_BUFFER,
        DesignFamily.MUX_FABRIC,
        DesignFamily.STREAM_PIPELINE,
    }:
        return [
            f"    wire [{spec.width - 1}:0] stimulus = counter;",
            f"    wire [{spec.width - 1}:0] observed;",
        ]
    if spec.family is DesignFamily.MULTIPLIER_CHAIN:
        return [
            f"    wire [{spec.width - 1}:0] stimulus = counter;",
            f"    wire [{(2 * spec.width) - 1}:0] observed;",
        ]
    raise ValueError(f"Unsupported design family: {spec.family}")


def _wrapper_instance(spec: DesignSpec) -> list[str]:
    module = spec.design_id
    if spec.family is DesignFamily.ADDER_TREE:
        ports = [".clk(clk)", ".data_in(stimulus)", ".data_out(observed)"]
    elif spec.family is DesignFamily.FIR_FILTER:
        ports = [".clk(clk)", ".sample_in(stimulus)", ".sample_out(observed)"]
    elif spec.family is DesignFamily.PIPELINE_CHAIN:
        ports = [".clk(clk)", ".data_in(stimulus)", ".data_out(observed)"]
    elif spec.family is DesignFamily.FSM_CONTROLLER:
        ports = [".clk(clk)", ".condition_in(stimulus)", ".data_out(observed)"]
    elif spec.family is DesignFamily.MULTIPLIER_CHAIN:
        ports = [".clk(clk)", ".a_in(stimulus)", ".b_in(counter)", ".data_out(observed)"]
    elif spec.family is DesignFamily.FIFO_BUFFER:
        ports = [
            ".clk(clk)",
            ".write_en(counter[0])",
            ".read_en(counter[1])",
            ".data_in(stimulus)",
            ".data_out(observed)",
            ".full()",
            ".empty()",
        ]
    elif spec.family is DesignFamily.MUX_FABRIC:
        input_count = 2**spec.stages
        ports = [
            ".clk(clk)",
            f".data_in({{{input_count}{{stimulus}}}})",
            ".select_in(counter)",
            ".data_out(observed)",
        ]
    elif spec.family is DesignFamily.STREAM_PIPELINE:
        ports = [
            ".clk(clk)",
            ".in_valid(1'b1)",
            ".out_ready(1'b1)",
            ".data_in(stimulus)",
            ".in_ready()",
            ".out_valid()",
            ".data_out(observed)",
        ]
    else:
        raise ValueError(f"Unsupported design family: {spec.family}")

    lines = [f"    {module} dut ("]
    lines.extend(
        f"        {port}{',' if idx < len(ports) - 1 else ''}"
        for idx, port in enumerate(ports)
    )
    lines.append("    );")
    return lines


def _wrapped_output_signal(spec: DesignSpec) -> str:
    if spec.family is DesignFamily.FIFO_BUFFER:
        return "observed ^ counter"
    return "observed"
