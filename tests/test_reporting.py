import unittest

from fpga_prediction.reporting import (
    render_prediction_report_html,
    summarize_prediction_payload,
)


class ReportingTests(unittest.TestCase):
    def test_summarize_prediction_payload_ranks_timing_and_congestion_risks(self) -> None:
        summary = summarize_prediction_payload(
            {
                "model": {"regression_target": "congestion_score"},
                "predictions": [
                    {
                        "sample_id": "safe",
                        "design_id": "a",
                        "target_clock_mhz": 100.0,
                        "regression_target": "congestion_score",
                        "predicted_regression_value": 0.1,
                        "predicted_congestion_score": 0.1,
                        "timing_probability": 0.9,
                        "predicted_timing_met": True,
                        "predicted_critical_path_cells": ["u0"],
                        "actual": {
                            "regression_target": "congestion_score",
                            "regression_value": 0.2,
                            "timing_met": True,
                        },
                    },
                    {
                        "sample_id": "risky",
                        "design_id": "b",
                        "target_clock_mhz": 200.0,
                        "regression_target": "congestion_score",
                        "predicted_regression_value": 0.8,
                        "predicted_congestion_score": 0.8,
                        "timing_probability": 0.2,
                        "predicted_timing_met": False,
                        "predicted_critical_path_cells": ["u0", "u1"],
                        "actual": {
                            "regression_target": "congestion_score",
                            "regression_value": 0.7,
                            "timing_met": False,
                        },
                    },
                ],
            },
            top_n=1,
        )

        self.assertEqual(summary["rows"], 2)
        self.assertEqual(summary["regression_target"], "congestion_score")
        self.assertEqual(summary["timing"]["predicted_fail_rows"], 1)
        self.assertAlmostEqual(summary["regression"]["mae"], 0.1)
        self.assertEqual(summary["regression"]["timing_accuracy"], 1.0)
        self.assertEqual(summary["top_timing_risks"][0]["sample_id"], "risky")
        self.assertEqual(summary["top_congestion_risks"][0]["sample_id"], "risky")
        self.assertEqual(
            summary["top_congestion_risks"][0]["congestion_metric"],
            "congestion_score",
        )
        self.assertEqual(summary["top_critical_path_cells"], [{"cell": "u0", "count": 2}])

    def test_summarize_prediction_payload_accepts_single_graph_prediction(self) -> None:
        summary = summarize_prediction_payload(
            {
                "model": {"regression_target": "wns"},
                "prediction": {
                    "sample_id": "one",
                    "predicted_wns_ns": -0.2,
                    "predicted_timing_met": False,
                },
            }
        )

        self.assertEqual(summary["rows"], 1)
        self.assertEqual(summary["timing"]["predicted_fail_rows"], 1)
        self.assertEqual(summary["top_timing_risks"][0]["sample_id"], "one")

    def test_summarize_prediction_payload_rejects_empty_top_n(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_n"):
            summarize_prediction_payload([], top_n=0)

    def test_render_prediction_report_html_escapes_prediction_values(self) -> None:
        html = render_prediction_report_html(
            {
                "rows": 1,
                "model": {"regression_target": "wns"},
                "regression_target": "wns",
                "timing": {"predicted_fail_rows": 1, "mean_timing_probability": 0.25},
                "regression": {"mae": 0.5},
                "top_timing_risks": [
                    {
                        "sample_id": "bad<script>",
                        "design_id": "demo",
                        "timing_probability": 0.25,
                    }
                ],
                "top_congestion_risks": [],
                "top_critical_path_cells": [{"cell": "u0", "count": 2}],
            }
        )

        self.assertIn("FPGA Prediction Risk Report", html)
        self.assertIn("bad&lt;script&gt;", html)
        self.assertNotIn("bad<script>", html)
        self.assertIn("Recurring Critical Path Cells", html)


if __name__ == "__main__":
    unittest.main()
