from __future__ import annotations

from collections.abc import Callable

from fpga_prediction.models import FpgaRunRecord, TimingMetrics, UtilizationMetrics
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
