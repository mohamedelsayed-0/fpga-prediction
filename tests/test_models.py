import unittest

from fpga_prediction.models import (
    FpgaRunRecord,
    RoutingMetrics,
    TimingMetrics,
    UtilizationMetrics,
)


class TimingMetricsTests(unittest.TestCase):
    def test_timing_met_uses_wns_sign(self) -> None:
        self.assertTrue(TimingMetrics(wns_ns=0.01).timing_met)
        self.assertFalse(TimingMetrics(wns_ns=-0.01).timing_met)
        self.assertIsNone(TimingMetrics().timing_met)


class FpgaRunRecordTests(unittest.TestCase):
    def test_to_dict_includes_nested_metrics_and_derived_timing_flag(self) -> None:
        record = FpgaRunRecord(
            design_id="fir_001",
            tool="vivado",
            device="xc7a35t",
            target_clock_mhz=200.0,
            timing=TimingMetrics(wns_ns=-0.2, tns_ns=-3.4),
            utilization=UtilizationMetrics(
                lut_count=1200,
                ff_count=900,
                bram_count=2.0,
                dsp_count=4,
            ),
            routing=RoutingMetrics(congestion_score=0.72),
            metadata={"source": "generated"},
        )

        data = record.to_dict()

        self.assertEqual(data["design_id"], "fir_001")
        self.assertFalse(data["timing"]["timing_met"])
        self.assertEqual(data["utilization"]["dsp_count"], 4)
        self.assertEqual(data["metadata"]["source"], "generated")


if __name__ == "__main__":
    unittest.main()
