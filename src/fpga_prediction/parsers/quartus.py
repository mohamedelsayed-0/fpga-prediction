from __future__ import annotations

from fpga_prediction.models import TimingMetrics, UtilizationMetrics

from .common import NUMBER, search_int, search_number


def parse_timing_report(text: str) -> TimingMetrics:
    return TimingMetrics(
        wns_ns=search_number(
            [
                rf"\bWNS(?:\(ns\))?\s*[=:|]\s*(?P<value>{NUMBER})",
                rf"\bSlack\s*[=:|]\s*(?P<value>{NUMBER})",
            ],
            text,
        ),
        tns_ns=search_number(
            [
                rf"\bTNS(?:\(ns\))?\s*[=:|]\s*(?P<value>{NUMBER})",
                rf"Total\s+Negative\s+Slack\s*[=:|]\s*(?P<value>{NUMBER})",
            ],
            text,
        ),
        critical_path_delay_ns=search_number(
            [
                rf"\bData\s+Delay\s*[=:|]\s*(?P<value>{NUMBER})\s*ns",
                rf"\bData\s+Path\s+Delay\s*[=:|]\s*(?P<value>{NUMBER})\s*ns",
            ],
            text,
        ),
        fmax_mhz=search_number(
            [
                rf"\bFmax\s*[=:|]\s*(?P<value>{NUMBER})\s*MHz",
                rf"Maximum\s+Frequency\s*[=:|]\s*(?P<value>{NUMBER})\s*MHz",
            ],
            text,
        ),
    )


def parse_utilization_report(text: str) -> UtilizationMetrics:
    return UtilizationMetrics(
        lut_count=search_int(
            [
                rf"^\s*Combinational\s+ALUTs\s*[=:|]\s*(?P<value>{NUMBER})\b",
                rf"^\s*ALUTs\s*[=:|]\s*(?P<value>{NUMBER})\b",
            ],
            text,
        ),
        ff_count=search_int(
            [rf"^\s*Total\s+registers\s*[=:|]\s*(?P<value>{NUMBER})\b"],
            text,
        ),
        bram_count=search_number(
            [
                rf"^\s*M20K\s+blocks\s*[=:|]\s*(?P<value>{NUMBER})\b",
                rf"^\s*Memory\s+blocks\s*[=:|]\s*(?P<value>{NUMBER})\b",
            ],
            text,
        ),
        dsp_count=search_int(
            [
                rf"^\s*DSP\s+blocks\s*[=:|]\s*(?P<value>{NUMBER})\b",
                rf"^\s*DSP\s+block\s+\d+-bit\s+elements\s*[=:|]\s*(?P<value>{NUMBER})\b",
            ],
            text,
        ),
    )
