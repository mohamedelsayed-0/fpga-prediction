from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from fpga_prediction.dataset import append_jsonl
from fpga_prediction.flows import (
    nextpnr_ice40_command,
    vivado_batch_command,
    yosys_ice40_command,
)
from fpga_prediction.ingest import build_nextpnr_run_record, build_run_record
from fpga_prediction.models import FpgaRunRecord

RunCommand = Callable[..., subprocess.CompletedProcess[bytes] | subprocess.CompletedProcess[str]]


def run_vivado_corpus(
    corpus_dir: str | Path,
    *,
    output_path: str | Path,
    runner: RunCommand = subprocess.run,
) -> list[FpgaRunRecord]:
    root = Path(corpus_dir)
    records: list[FpgaRunRecord] = []

    for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        design_dir = root / Path(entry["rtl_path"]).parent
        script_path = design_dir / "run_vivado.tcl"

        runner(
            vivado_batch_command(script_path.name),
            cwd=design_dir,
            check=True,
        )

        record = build_run_record(
            design_id=entry["design_id"],
            tool="vivado",
            device=entry.get("device"),
            target_clock_mhz=entry.get("target_clock_mhz"),
            timing_report=(design_dir / "reports" / "timing_summary.rpt").read_text(
                encoding="utf-8"
            ),
            utilization_report=(design_dir / "reports" / "utilization.rpt").read_text(
                encoding="utf-8"
            ),
        )
        append_jsonl(output_path, record)
        records.append(record)

    return records


def run_openflow_corpus(
    corpus_dir: str | Path,
    *,
    output_path: str | Path,
    device: str = "hx8k",
    package: str = "ct256",
    runner: RunCommand = subprocess.run,
) -> list[FpgaRunRecord]:
    root = Path(corpus_dir)
    records: list[FpgaRunRecord] = []

    for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        design_dir = root / Path(entry["rtl_path"]).parent

        with (design_dir / "yosys.log").open("w", encoding="utf-8") as yosys_log:
            runner(
                yosys_ice40_command(top_module=entry["design_id"]),
                cwd=design_dir,
                check=True,
                stdout=yosys_log,
            )

        runner(
            nextpnr_ice40_command(
                target_clock_mhz=entry["target_clock_mhz"],
                device=device,
                package=package,
            ),
            cwd=design_dir,
            check=True,
        )

        record = build_nextpnr_run_record(
            design_id=entry["design_id"],
            device=f"ice40-{device}-{package}",
            target_clock_mhz=entry["target_clock_mhz"],
            nextpnr_report=(design_dir / "nextpnr_report.json").read_text(
                encoding="utf-8"
            ),
            yosys_netlist=(design_dir / "design.json").read_text(encoding="utf-8"),
        )
        append_jsonl(output_path, record)
        records.append(record)

    return records
