from __future__ import annotations

from collections.abc import Callable

from fpga_prediction.models import (
    FpgaRunRecord,
    RoutingMetrics,
    TimingMetrics,
    UtilizationMetrics,
)
from fpga_prediction.parsers.quartus import (
    parse_timing_report as parse_quartus_timing_report,
)
from fpga_prediction.parsers.quartus import (
    parse_utilization_report as parse_quartus_utilization_report,
)
from fpga_prediction.parsers.vivado import (
    parse_timing_report as parse_vivado_timing_report,
)
from fpga_prediction.parsers.vivado import (
    parse_utilization_report as parse_vivado_utilization_report,
)
from fpga_prediction.parsers.nextpnr import (
    parse_nextpnr_log_routing,
    parse_nextpnr_report,
    parse_yosys_netlist,
)

TimingParser = Callable[[str], TimingMetrics]
UtilizationParser = Callable[[str], UtilizationMetrics]

PARSERS: dict[str, tuple[TimingParser, UtilizationParser]] = {
    "quartus": (parse_quartus_timing_report, parse_quartus_utilization_report),
    "vivado": (parse_vivado_timing_report, parse_vivado_utilization_report),
}


def build_run_record(
    *,
    design_id: str,
    tool: str,
    timing_report: str,
    utilization_report: str,
    device: str | None = None,
    target_clock_mhz: float | None = None,
) -> FpgaRunRecord:
    normalized_tool = tool.lower()
    try:
        parse_timing, parse_utilization = PARSERS[normalized_tool]
    except KeyError as exc:
        supported = ", ".join(sorted(PARSERS))
        raise ValueError(f"Unsupported tool '{tool}'. Expected one of: {supported}") from exc

    return FpgaRunRecord(
        design_id=design_id,
        tool=normalized_tool,
        device=device,
        target_clock_mhz=target_clock_mhz,
        timing=parse_timing(timing_report),
        utilization=parse_utilization(utilization_report),
    )


def build_nextpnr_run_record(
    *,
    design_id: str,
    nextpnr_report: str,
    yosys_netlist: str,
    device: str,
    target_clock_mhz: float,
    design_metadata: dict[str, object] | None = None,
    route_seed: int | None = None,
    nextpnr_log: str | None = None,
) -> FpgaRunRecord:
    timing, utilization, metadata = parse_nextpnr_report(nextpnr_report)
    synthesized_counts = parse_yosys_netlist(yosys_netlist, top_module=design_id)
    routing = RoutingMetrics()
    if nextpnr_log is not None:
        routing, routing_metadata = parse_nextpnr_log_routing(nextpnr_log)
        metadata.update(routing_metadata)

    utilization = UtilizationMetrics(
        lut_count=synthesized_counts["lut_count"],
        ff_count=synthesized_counts["ff_count"],
        bram_count=utilization.bram_count,
        dsp_count=None,
    )
    metadata["yosys_counts"] = synthesized_counts
    if design_metadata:
        metadata["design"] = design_metadata
    if route_seed is not None:
        metadata["route_seed"] = route_seed

    return FpgaRunRecord(
        design_id=design_id,
        tool="nextpnr-ice40",
        device=device,
        target_clock_mhz=target_clock_mhz,
        timing=timing,
        utilization=utilization,
        routing=routing,
        metadata=metadata,
    )
