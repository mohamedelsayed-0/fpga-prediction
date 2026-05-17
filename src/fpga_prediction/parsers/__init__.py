from .quartus import parse_timing_report as parse_quartus_timing_report
from .quartus import parse_utilization_report as parse_quartus_utilization_report
from .nextpnr import parse_nextpnr_report, parse_yosys_netlist
from .vivado import parse_timing_report as parse_vivado_timing_report
from .vivado import parse_utilization_report as parse_vivado_utilization_report

__all__ = [
    "parse_nextpnr_report",
    "parse_quartus_timing_report",
    "parse_quartus_utilization_report",
    "parse_vivado_timing_report",
    "parse_vivado_utilization_report",
    "parse_yosys_netlist",
]
