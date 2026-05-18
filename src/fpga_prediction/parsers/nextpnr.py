from __future__ import annotations

import json
from collections import Counter
from typing import Any

from fpga_prediction.models import TimingMetrics, UtilizationMetrics


def parse_nextpnr_report(text: str) -> tuple[TimingMetrics, UtilizationMetrics, dict[str, Any]]:
    report = json.loads(text)
    fmax_entries = report.get("fmax", {})
    limiting_clock = min(
        fmax_entries.values(),
        key=lambda clock: float(clock["achieved"]),
        default=None,
    )

    fmax_mhz = None
    target_clock_mhz = None
    critical_path_delay_ns = None
    wns_ns = None
    if limiting_clock:
        fmax_mhz = float(limiting_clock["achieved"])
        target_clock_mhz = float(limiting_clock["constraint"])
        critical_path_delay_ns = 1000.0 / fmax_mhz
        wns_ns = (1000.0 / target_clock_mhz) - critical_path_delay_ns

    utilization = report.get("utilization", {})
    metrics = UtilizationMetrics(
        lut_count=_used(utilization, "ICESTORM_LC"),
        bram_count=_used_float(utilization, "ICESTORM_RAM"),
    )

    metadata = {
        "nextpnr_fmax": fmax_entries,
        "nextpnr_utilization": utilization,
        "critical_path": _extract_clock_critical_path(report),
    }
    return (
        TimingMetrics(
            wns_ns=wns_ns,
            critical_path_delay_ns=critical_path_delay_ns,
            fmax_mhz=fmax_mhz,
        ),
        metrics,
        metadata,
    )


def parse_yosys_netlist(text: str, *, top_module: str) -> dict[str, int]:
    netlist = json.loads(text)
    cell_types = Counter(
        cell["type"] for cell in netlist["modules"][top_module]["cells"].values()
    )
    return {
        "lut_count": cell_types["SB_LUT4"],
        "ff_count": sum(
            count for cell_type, count in cell_types.items() if cell_type.startswith("SB_DFF")
        ),
        "carry_count": cell_types["SB_CARRY"],
    }


def _used(utilization: dict[str, Any], resource: str) -> int | None:
    if resource not in utilization:
        return None
    return int(utilization[resource]["used"])


def _used_float(utilization: dict[str, Any], resource: str) -> float | None:
    if resource not in utilization:
        return None
    return float(utilization[resource]["used"])


def _extract_clock_critical_path(report: dict[str, Any]) -> dict[str, Any] | None:
    for path in report.get("critical_paths", []):
        if path.get("from") != path.get("to"):
            continue

        cells: list[str] = []
        logic_delay_ns = 0.0
        routing_delay_ns = 0.0
        for step in path.get("path", []):
            if step.get("type") == "routing":
                routing_delay_ns += float(step.get("delay", 0.0))
            else:
                logic_delay_ns += float(step.get("delay", 0.0))

            for endpoint in ("from", "to"):
                cell = step.get(endpoint, {}).get("cell")
                if cell and cell not in cells:
                    cells.append(cell)

        return {
            "clock": path.get("from"),
            "cells": cells,
            "logic_delay_ns": logic_delay_ns,
            "routing_delay_ns": routing_delay_ns,
            "total_delay_ns": logic_delay_ns + routing_delay_ns,
        }
    return None
