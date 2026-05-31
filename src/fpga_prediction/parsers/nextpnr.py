from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from fpga_prediction.models import RoutingMetrics, TimingMetrics, UtilizationMetrics


def parse_nextpnr_report(text: str) -> tuple[TimingMetrics, UtilizationMetrics, dict[str, Any]]:
    report = json.loads(text)
    fmax_entries = report.get("fmax", {})
    limiting_clock_name, limiting_clock = _limiting_fmax_clock(fmax_entries)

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
        "nextpnr_limiting_clock": limiting_clock_name,
        "nextpnr_utilization": utilization,
        "critical_path": _extract_clock_critical_path(report, limiting_clock_name),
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


def parse_nextpnr_log_routing(text: str) -> tuple[RoutingMetrics, dict[str, Any]]:
    routed_arcs = _last_int_match(r"Routing\s+(?P<value>\d+)\s+arcs\.", text)
    iteration_rows = [
        {
            "iteration": int(match.group("iteration")),
            "with_ripup": int(match.group("with_ripup")),
            "without_ripup": int(match.group("without_ripup")),
            "remaining": int(match.group("remaining")),
        }
        for match in re.finditer(
            r"Info:\s+(?P<iteration>\d+)\s+\|\s+"
            r"(?P<with_ripup>\d+)\s+(?P<without_ripup>\d+)\s+\|\s+"
            r"\d+\s+\d+\s+\|\s+(?P<remaining>\d+)\|",
            text,
        )
    ]
    final_remaining = (
        iteration_rows[-1]["remaining"] if iteration_rows else None
    )
    max_remaining = (
        max(row["remaining"] for row in iteration_rows) if iteration_rows else None
    )
    ripup_ratio = None
    if routed_arcs and iteration_rows:
        ripup_ratio = iteration_rows[-1]["with_ripup"] / routed_arcs

    metrics = RoutingMetrics(
        congestion_score=(
            max_remaining / routed_arcs
            if routed_arcs and max_remaining is not None
            else None
        ),
        routing_overflow=float(final_remaining)
        if final_remaining is not None
        else None,
        wire_utilization=ripup_ratio,
    )
    return metrics, {
        "nextpnr_routing": {
            "routed_arcs": routed_arcs,
            "max_remaining_arcs": max_remaining,
            "final_remaining_arcs": final_remaining,
            "ripup_arc_ratio": ripup_ratio,
        }
    }


def _used(utilization: dict[str, Any], resource: str) -> int | None:
    if resource not in utilization:
        return None
    return int(utilization[resource]["used"])


def _limiting_fmax_clock(
    fmax_entries: dict[str, Any],
) -> tuple[str | None, dict[str, Any] | None]:
    if not fmax_entries:
        return None, None
    return min(
        fmax_entries.items(),
        key=lambda item: _fmax_slack_ns(item[1]),
    )


def _fmax_slack_ns(clock: dict[str, Any]) -> float:
    achieved_mhz = float(clock["achieved"])
    constraint_mhz = float(clock["constraint"])
    return (1000.0 / constraint_mhz) - (1000.0 / achieved_mhz)


def _used_float(utilization: dict[str, Any], resource: str) -> float | None:
    if resource not in utilization:
        return None
    return float(utilization[resource]["used"])


def _last_int_match(pattern: str, text: str) -> int | None:
    matches = list(re.finditer(pattern, text))
    if not matches:
        return None
    return int(matches[-1].group("value"))


def _extract_clock_critical_path(
    report: dict[str, Any],
    clock_name: str | None,
) -> dict[str, Any] | None:
    same_clock_paths = [
        path
        for path in report.get("critical_paths", [])
        if path.get("from") == path.get("to")
    ]
    if not same_clock_paths:
        return None

    matching_paths = [
        path
        for path in same_clock_paths
        if _path_matches_clock(path, clock_name)
    ]
    path = (matching_paths or same_clock_paths)[0]

    return _critical_path_payload(path)


def _path_matches_clock(path: dict[str, Any], clock_name: str | None) -> bool:
    if clock_name is None:
        return True
    path_clock = path.get("from")
    return path_clock in {clock_name, f"posedge {clock_name}", f"negedge {clock_name}"}


def _critical_path_payload(path: dict[str, Any]) -> dict[str, Any]:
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
