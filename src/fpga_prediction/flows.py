from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def render_vivado_tcl(*, top_module: str, part: str) -> str:
    return "\n".join(
        [
            "read_verilog design.v",
            "read_xdc constraints.xdc",
            f"synth_design -top {top_module} -part {part}",
            "opt_design",
            "place_design",
            "route_design",
            "file mkdir reports",
            "report_timing_summary -file reports/timing_summary.rpt",
            "report_utilization -file reports/utilization.rpt",
            "report_route_status -file reports/route_status.rpt",
            "",
        ]
    )


def write_vivado_jobs(
    corpus_dir: str | Path,
    *,
    part: str,
    manifest_name: str = "manifest.jsonl",
) -> list[Path]:
    root = Path(corpus_dir)
    manifest_path = root / manifest_name
    written_paths: list[Path] = []

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        design_dir = root / Path(entry["rtl_path"]).parent
        script_path = design_dir / "run_vivado.tcl"
        script_path.write_text(
            render_vivado_tcl(top_module=entry["design_id"], part=part),
            encoding="utf-8",
        )
        written_paths.append(script_path)

    return written_paths


def vivado_batch_command(script_path: str | Path) -> list[str]:
    return ["vivado", "-mode", "batch", "-source", str(script_path)]


def yosys_ice40_command(*, top_module: str) -> list[str]:
    script = f"read_verilog design.v; synth_ice40 -top {top_module} -json design.json"
    return ["yosys", "-p", script]


def nextpnr_ice40_command(
    *,
    target_clock_mhz: float,
    device: str = "hx8k",
    package: str = "ct256",
    seed: int | None = None,
    pcf_path: str | Path | None = None,
) -> list[str]:
    command = [
        "nextpnr-ice40",
        f"--{device}",
        "--package",
        package,
        "--json",
        "design.json",
        "--asc",
        "design.asc",
        "--freq",
        str(target_clock_mhz),
        "--timing-allow-fail",
    ]
    if pcf_path is None:
        command.append("--pcf-allow-unconstrained")
    else:
        command.extend(["--pcf", str(pcf_path)])
    command.extend(
        [
        "--report",
        "nextpnr_report.json",
        "--write",
        "routed.json",
        "--log",
        "nextpnr.log",
        ]
    )
    if seed is not None:
        command.extend(["--seed", str(seed)])
    return command


def icepack_command(
    *,
    asc_path: str | Path = "design.asc",
    bitstream_path: str | Path = "design.bin",
) -> list[str]:
    return ["icepack", str(asc_path), str(bitstream_path)]


def iceprog_command(bitstream_path: str | Path = "design.bin") -> list[str]:
    return ["iceprog", str(bitstream_path)]
