from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from fpga_prediction.designs import DesignFamily, DesignSpec, render_verilog

DEFAULT_SWEEP_FREQUENCIES_MHZ = (
    25.0,
    50.0,
    75.0,
    100.0,
    125.0,
    150.0,
    200.0,
    250.0,
    300.0,
    400.0,
)


def default_design_specs() -> list[DesignSpec]:
    return [
        DesignSpec("adder_tree_w8_s2", DesignFamily.ADDER_TREE, width=8, stages=2),
        DesignSpec("adder_tree_w8_s3", DesignFamily.ADDER_TREE, width=8, stages=3),
        DesignSpec("adder_tree_w8_s4", DesignFamily.ADDER_TREE, width=8, stages=4),
        DesignSpec("adder_tree_w10_s3", DesignFamily.ADDER_TREE, width=10, stages=3),
        DesignSpec("adder_tree_w12_s2", DesignFamily.ADDER_TREE, width=12, stages=2),
        DesignSpec("adder_tree_w12_s3", DesignFamily.ADDER_TREE, width=12, stages=3),
        DesignSpec("adder_tree_w16_s2", DesignFamily.ADDER_TREE, width=16, stages=2),
        DesignSpec("adder_tree_w16_s3", DesignFamily.ADDER_TREE, width=16, stages=3),
        DesignSpec("fir_w8_t4", DesignFamily.FIR_FILTER, width=8, stages=1, taps=4),
        DesignSpec("fir_w8_t8", DesignFamily.FIR_FILTER, width=8, stages=1, taps=8),
        DesignSpec("fir_w8_t16", DesignFamily.FIR_FILTER, width=8, stages=1, taps=16),
        DesignSpec("fir_w12_t4", DesignFamily.FIR_FILTER, width=12, stages=1, taps=4),
        DesignSpec("fir_w12_t8", DesignFamily.FIR_FILTER, width=12, stages=1, taps=8),
        DesignSpec("fir_w12_t16", DesignFamily.FIR_FILTER, width=12, stages=1, taps=16),
        DesignSpec("fir_w16_t8", DesignFamily.FIR_FILTER, width=16, stages=1, taps=8),
        DesignSpec("fir_w16_t16", DesignFamily.FIR_FILTER, width=16, stages=1, taps=16),
        DesignSpec("pipe_w8_s4", DesignFamily.PIPELINE_CHAIN, width=8, stages=4),
        DesignSpec("pipe_w8_s8", DesignFamily.PIPELINE_CHAIN, width=8, stages=8),
        DesignSpec("pipe_w8_s16", DesignFamily.PIPELINE_CHAIN, width=8, stages=16),
        DesignSpec("pipe_w16_s4", DesignFamily.PIPELINE_CHAIN, width=16, stages=4),
        DesignSpec("pipe_w16_s8", DesignFamily.PIPELINE_CHAIN, width=16, stages=8),
        DesignSpec("pipe_w32_s4", DesignFamily.PIPELINE_CHAIN, width=32, stages=4),
        DesignSpec("pipe_w32_s8", DesignFamily.PIPELINE_CHAIN, width=32, stages=8),
        DesignSpec("pipe_w32_s16", DesignFamily.PIPELINE_CHAIN, width=32, stages=16),
        DesignSpec("fsm_w8_s16", DesignFamily.FSM_CONTROLLER, width=8, stages=16),
        DesignSpec("fsm_w8_s4", DesignFamily.FSM_CONTROLLER, width=8, stages=4),
        DesignSpec("fsm_w8_s8", DesignFamily.FSM_CONTROLLER, width=8, stages=8),
        DesignSpec("fsm_w12_s4", DesignFamily.FSM_CONTROLLER, width=12, stages=4),
        DesignSpec("fsm_w12_s8", DesignFamily.FSM_CONTROLLER, width=12, stages=8),
        DesignSpec("fsm_w16_s4", DesignFamily.FSM_CONTROLLER, width=16, stages=4),
        DesignSpec("fsm_w16_s8", DesignFamily.FSM_CONTROLLER, width=16, stages=8),
        DesignSpec("fsm_w16_s16", DesignFamily.FSM_CONTROLLER, width=16, stages=16),
        DesignSpec("mul_w4_s2", DesignFamily.MULTIPLIER_CHAIN, width=4, stages=2),
        DesignSpec("mul_w4_s4", DesignFamily.MULTIPLIER_CHAIN, width=4, stages=4),
        DesignSpec("mul_w8_s2", DesignFamily.MULTIPLIER_CHAIN, width=8, stages=2),
        DesignSpec("mul_w8_s4", DesignFamily.MULTIPLIER_CHAIN, width=8, stages=4),
        DesignSpec("mul_w12_s2", DesignFamily.MULTIPLIER_CHAIN, width=12, stages=2),
        DesignSpec("mul_w12_s4", DesignFamily.MULTIPLIER_CHAIN, width=12, stages=4),
        DesignSpec("mul_w16_s2", DesignFamily.MULTIPLIER_CHAIN, width=16, stages=2),
        DesignSpec("mul_w16_s4", DesignFamily.MULTIPLIER_CHAIN, width=16, stages=4),
        DesignSpec("fifo_w8_d4", DesignFamily.FIFO_BUFFER, width=8, stages=4),
        DesignSpec("fifo_w8_d8", DesignFamily.FIFO_BUFFER, width=8, stages=8),
        DesignSpec("fifo_w8_d16", DesignFamily.FIFO_BUFFER, width=8, stages=16),
        DesignSpec("fifo_w16_d8", DesignFamily.FIFO_BUFFER, width=16, stages=8),
        DesignSpec("fifo_w16_d16", DesignFamily.FIFO_BUFFER, width=16, stages=16),
        DesignSpec("fifo_w32_d4", DesignFamily.FIFO_BUFFER, width=32, stages=4),
        DesignSpec("fifo_w32_d8", DesignFamily.FIFO_BUFFER, width=32, stages=8),
        DesignSpec("fifo_w32_d16", DesignFamily.FIFO_BUFFER, width=32, stages=16),
        DesignSpec("mux_w8_s2", DesignFamily.MUX_FABRIC, width=8, stages=2),
        DesignSpec("mux_w8_s3", DesignFamily.MUX_FABRIC, width=8, stages=3),
        DesignSpec("mux_w8_s4", DesignFamily.MUX_FABRIC, width=8, stages=4),
        DesignSpec("mux_w12_s2", DesignFamily.MUX_FABRIC, width=12, stages=2),
        DesignSpec("mux_w12_s3", DesignFamily.MUX_FABRIC, width=12, stages=3),
        DesignSpec("mux_w16_s3", DesignFamily.MUX_FABRIC, width=16, stages=3),
        DesignSpec("mux_w24_s2", DesignFamily.MUX_FABRIC, width=24, stages=2),
        DesignSpec("mux_w32_s2", DesignFamily.MUX_FABRIC, width=32, stages=2),
        DesignSpec("stream_w8_s2", DesignFamily.STREAM_PIPELINE, width=8, stages=2),
        DesignSpec("stream_w8_s4", DesignFamily.STREAM_PIPELINE, width=8, stages=4),
        DesignSpec("stream_w8_s8", DesignFamily.STREAM_PIPELINE, width=8, stages=8),
        DesignSpec("stream_w16_s4", DesignFamily.STREAM_PIPELINE, width=16, stages=4),
        DesignSpec("stream_w16_s8", DesignFamily.STREAM_PIPELINE, width=16, stages=8),
        DesignSpec("stream_w32_s2", DesignFamily.STREAM_PIPELINE, width=32, stages=2),
        DesignSpec("stream_w32_s4", DesignFamily.STREAM_PIPELINE, width=32, stages=4),
        DesignSpec("stream_w32_s8", DesignFamily.STREAM_PIPELINE, width=32, stages=8),
    ]


def render_xdc_clock_constraint(target_clock_mhz: float) -> str:
    period_ns = 1000.0 / target_clock_mhz
    return f"create_clock -name clk -period {period_ns:.3f} [get_ports clk]\n"


def render_sdc_clock_constraint(target_clock_mhz: float) -> str:
    period_ns = 1000.0 / target_clock_mhz
    return f"create_clock -period {period_ns:.3f} [get_ports clk]\n"


def write_corpus(
    output_dir: str | Path,
    specs: Iterable[DesignSpec],
    *,
    target_clock_mhz: float,
) -> Path:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.jsonl"

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for spec in specs:
            design_dir = root / spec.design_id
            design_dir.mkdir(parents=True, exist_ok=True)

            rtl_path = design_dir / "design.v"
            xdc_path = design_dir / "constraints.xdc"
            sdc_path = design_dir / "constraints.sdc"
            metadata_path = design_dir / "metadata.json"

            rtl_path.write_text(render_verilog(spec), encoding="utf-8")
            xdc_path.write_text(
                render_xdc_clock_constraint(target_clock_mhz),
                encoding="utf-8",
            )
            sdc_path.write_text(
                render_sdc_clock_constraint(target_clock_mhz),
                encoding="utf-8",
            )

            metadata = spec.metadata() | {"target_clock_mhz": target_clock_mhz}
            metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            manifest_entry = {
                **metadata,
                "rtl_path": rtl_path.relative_to(root).as_posix(),
                "xdc_path": xdc_path.relative_to(root).as_posix(),
                "sdc_path": sdc_path.relative_to(root).as_posix(),
                "metadata_path": metadata_path.relative_to(root).as_posix(),
            }
            manifest.write(json.dumps(manifest_entry, sort_keys=True))
            manifest.write("\n")

    return manifest_path
