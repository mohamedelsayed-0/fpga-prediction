from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fpga_prediction.corpus import default_design_specs, write_corpus
from fpga_prediction.dataset import append_jsonl
from fpga_prediction.flows import (
    icepack_command,
    iceprog_command,
    nextpnr_ice40_command,
    vivado_batch_command,
    yosys_ice40_command,
)
from fpga_prediction.identifiers import frequency_dir_name, run_key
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
            vivado_batch_command(script_path.resolve()),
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
    route_seed: int | None = None,
    pcf_path: str | Path | None = None,
    pack_bitstream: bool = False,
    program_device: bool = False,
    continue_on_error: bool = False,
    failure_output_path: str | Path | None = None,
    skip_run_keys: set[tuple[str, float, int | None]] | None = None,
    runner: RunCommand = subprocess.run,
) -> list[FpgaRunRecord]:
    if program_device and pcf_path is None:
        raise ValueError("Programming an FPGA requires a board-specific PCF file.")

    root = Path(corpus_dir)
    records: list[FpgaRunRecord] = []

    for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if "target_clock_mhz" not in entry:
            raise ValueError(
                f"Manifest entry for design '{entry.get('design_id', '<unknown>')}' "
                "is missing target_clock_mhz."
            )
        design_dir = root / Path(entry["rtl_path"]).parent
        sample_key = run_key(
            entry["design_id"],
            entry["target_clock_mhz"],
            route_seed=route_seed,
        )
        if skip_run_keys is not None and sample_key in skip_run_keys:
            print(
                f"[openflow] skipping {entry['design_id']} @ {entry['target_clock_mhz']:.3f} MHz",
                flush=True,
            )
            continue
        seed_suffix = f", seed {route_seed}" if route_seed is not None else ""
        print(
            f"[openflow] {entry['design_id']} @ {entry['target_clock_mhz']:.3f} MHz{seed_suffix}",
            flush=True,
        )

        try:
            with (design_dir / "yosys.log").open("w", encoding="utf-8") as yosys_log:
                runner(
                    yosys_ice40_command(top_module=entry["design_id"]),
                    cwd=design_dir,
                    check=True,
                    stdout=yosys_log,
                )
        except subprocess.CalledProcessError as exc:
            _handle_openflow_failure(
                exc,
                entry=entry | {"route_seed": route_seed},
                stage="yosys",
                failure_output_path=failure_output_path,
                continue_on_error=continue_on_error,
            )
            continue

        try:
            runner(
                nextpnr_ice40_command(
                    target_clock_mhz=entry["target_clock_mhz"],
                    device=device,
                    package=package,
                    seed=route_seed,
                    pcf_path=pcf_path,
                ),
                cwd=design_dir,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            _handle_openflow_failure(
                exc,
                entry=entry | {"route_seed": route_seed},
                stage="nextpnr",
                failure_output_path=failure_output_path,
                continue_on_error=continue_on_error,
            )
            continue

        if pack_bitstream or program_device:
            try:
                runner(
                    icepack_command(),
                    cwd=design_dir,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                _handle_openflow_failure(
                    exc,
                    entry=entry | {"route_seed": route_seed},
                    stage="icepack",
                    failure_output_path=failure_output_path,
                    continue_on_error=continue_on_error,
                )
                continue

        if program_device:
            try:
                runner(
                    iceprog_command(),
                    cwd=design_dir,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                _handle_openflow_failure(
                    exc,
                    entry=entry | {"route_seed": route_seed},
                    stage="iceprog",
                    failure_output_path=failure_output_path,
                    continue_on_error=continue_on_error,
                )
                continue

        record = build_nextpnr_run_record(
            design_id=entry["design_id"],
            device=f"ice40-{device}-{package}",
            target_clock_mhz=entry["target_clock_mhz"],
            nextpnr_report=(design_dir / "nextpnr_report.json").read_text(
                encoding="utf-8"
            ),
            nextpnr_log=_read_optional_text(design_dir / "nextpnr.log"),
            yosys_netlist=(design_dir / "design.json").read_text(encoding="utf-8"),
            design_metadata=_design_metadata_from_entry(entry),
            route_seed=route_seed,
        )
        if pack_bitstream or program_device:
            record.metadata["bitstream_path"] = "design.bin"
        if pcf_path is not None:
            record.metadata["pcf_path"] = str(pcf_path)
        if program_device:
            record.metadata["programmed"] = True
        append_jsonl(output_path, record)
        records.append(record)
        if skip_run_keys is not None:
            skip_run_keys.add(sample_key)

    return records


def run_openflow_sweep(
    output_root: str | Path,
    *,
    frequencies_mhz: list[float],
    dataset_path: str | Path,
    failure_output_path: str | Path | None = None,
    device: str = "hx8k",
    package: str = "ct256",
    route_seeds: list[int] | None = None,
    pcf_path: str | Path | None = None,
    pack_bitstream: bool = False,
    program_device: bool = False,
    resume: bool = False,
    continue_on_error: bool = True,
    specs: list[Any] | None = None,
    runner: RunCommand = subprocess.run,
) -> list[FpgaRunRecord]:
    root = Path(output_root)
    records: list[FpgaRunRecord] = []
    selected_specs = specs or default_design_specs()
    completed_run_keys = _existing_run_keys(dataset_path) if resume else None

    seeds = route_seeds or [None]
    for route_seed in seeds:
        for frequency in frequencies_mhz:
            corpus_dir = _sweep_corpus_dir(root, frequency, route_seed=route_seed)
            print(f"[sweep] preparing {frequency:.3f} MHz in {corpus_dir}", flush=True)
            write_corpus(
                corpus_dir,
                selected_specs,
                target_clock_mhz=frequency,
            )
            records.extend(
                run_openflow_corpus(
                    corpus_dir,
                    output_path=dataset_path,
                    device=device,
                    package=package,
                    route_seed=route_seed,
                    pcf_path=pcf_path,
                    pack_bitstream=pack_bitstream,
                    program_device=program_device,
                    continue_on_error=continue_on_error,
                    failure_output_path=failure_output_path,
                    skip_run_keys=completed_run_keys,
                    runner=runner,
                )
            )

    return records


def _handle_openflow_failure(
    exc: subprocess.CalledProcessError,
    *,
    entry: dict[str, Any],
    stage: str,
    failure_output_path: str | Path | None,
    continue_on_error: bool,
) -> None:
    if failure_output_path is not None:
        _append_jsonl(
            failure_output_path,
            {
                "design_id": entry["design_id"],
                "target_clock_mhz": entry.get("target_clock_mhz"),
                "route_seed": entry.get("route_seed"),
                "stage": stage,
                "returncode": exc.returncode,
                "command": list(exc.cmd) if isinstance(exc.cmd, (list, tuple)) else exc.cmd,
            },
        )
    if not continue_on_error:
        raise exc


def _append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


def _design_metadata_from_entry(entry: dict[str, Any]) -> dict[str, object]:
    keys = ("family", "width", "stages", "taps")
    return {key: entry[key] for key in keys if key in entry}


def _read_optional_text(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _sweep_corpus_dir(root: Path, frequency_mhz: float, *, route_seed: int | None) -> Path:
    if route_seed is None:
        return root / frequency_dir_name(frequency_mhz)
    return root / f"seed_{route_seed}" / frequency_dir_name(frequency_mhz)


def _existing_run_keys(path: str | Path) -> set[tuple[str, float, int | None]]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        return set()
    return {
        run_key(
            row["design_id"],
            row["target_clock_mhz"],
            route_seed=row.get("metadata", {}).get("route_seed"),
        )
        for row in (
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
