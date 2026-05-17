from __future__ import annotations

import re

from fpga_prediction.models import TimingMetrics, UtilizationMetrics

from .common import NUMBER, search_int, search_number


def parse_timing_report(text: str) -> TimingMetrics:
    summary_match = re.search(
        rf"WNS\(ns\)\s+TNS\(ns\).*?\n[^\n]*\n\s*(?P<wns>{NUMBER})\s+(?P<tns>{NUMBER})",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    wns_ns = None
    tns_ns = None
    if summary_match:
        wns_ns = float(summary_match.group("wns").replace(",", ""))
        tns_ns = float(summary_match.group("tns").replace(",", ""))
    else:
        wns_ns = search_number(
            [rf"\bWNS(?:\(ns\))?\s*[=:|]\s*(?P<value>{NUMBER})"],
            text,
        )
        tns_ns = search_number(
            [rf"\bTNS(?:\(ns\))?\s*[=:|]\s*(?P<value>{NUMBER})"],
            text,
        )

    critical_path_delay_ns = search_number(
        [
            rf"Data\s+Path\s+Delay\s*:\s*(?P<value>{NUMBER})\s*ns",
            rf"Critical\s+Path\s+Delay\s*:\s*(?P<value>{NUMBER})\s*ns",
        ],
        text,
    )
    fmax_mhz = search_number(
        [
            rf"\bFmax\s*[=:|]\s*(?P<value>{NUMBER})\s*MHz",
            rf"Maximum\s+Frequency\s*[=:|]\s*(?P<value>{NUMBER})\s*MHz",
        ],
        text,
    )

    return TimingMetrics(
        wns_ns=wns_ns,
        tns_ns=tns_ns,
        critical_path_delay_ns=critical_path_delay_ns,
        fmax_mhz=fmax_mhz,
    )


def parse_utilization_report(text: str) -> UtilizationMetrics:
    return UtilizationMetrics(
        lut_count=search_int(
            [rf"^\s*\|?\s*Slice\s+LUTs\s*\|?\s*(?P<value>{NUMBER})\b"],
            text,
        ),
        ff_count=search_int(
            [rf"^\s*\|?\s*Slice\s+Registers\s*\|?\s*(?P<value>{NUMBER})\b"],
            text,
        ),
        bram_count=search_number(
            [rf"^\s*\|?\s*Block\s+RAM\s+Tile\s*\|?\s*(?P<value>{NUMBER})\b"],
            text,
        ),
        dsp_count=search_int(
            [rf"^\s*\|?\s*DSPs?\s*\|?\s*(?P<value>{NUMBER})\b"],
            text,
        ),
    )
