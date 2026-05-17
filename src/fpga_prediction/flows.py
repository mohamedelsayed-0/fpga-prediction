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
