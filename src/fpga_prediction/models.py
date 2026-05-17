from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TimingMetrics:
    wns_ns: float | None = None
    tns_ns: float | None = None
    critical_path_delay_ns: float | None = None
    fmax_mhz: float | None = None

    @property
    def timing_met(self) -> bool | None:
        if self.wns_ns is None:
            return None
        return self.wns_ns >= 0


@dataclass(frozen=True)
class UtilizationMetrics:
    lut_count: int | None = None
    ff_count: int | None = None
    bram_count: float | None = None
    dsp_count: int | None = None


@dataclass(frozen=True)
class RoutingMetrics:
    congestion_score: float | None = None
    routing_overflow: float | None = None
    wire_utilization: float | None = None


@dataclass(frozen=True)
class FpgaRunRecord:
    design_id: str
    tool: str
    device: str | None
    target_clock_mhz: float | None
    timing: TimingMetrics
    utilization: UtilizationMetrics
    routing: RoutingMetrics = field(default_factory=RoutingMetrics)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["timing"]["timing_met"] = self.timing.timing_met
        return data
