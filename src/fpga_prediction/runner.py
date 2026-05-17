from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from fpga_prediction.dataset import append_jsonl
from fpga_prediction.flows import vivado_batch_command
from fpga_prediction.ingest import build_run_record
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
