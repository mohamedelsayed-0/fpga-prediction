import json
import unittest

from fpga_prediction.parsers.nextpnr import (
    parse_nextpnr_log_routing,
    parse_nextpnr_report,
    parse_yosys_netlist,
)


class NextpnrParserTests(unittest.TestCase):
    def test_parse_nextpnr_report(self) -> None:
        report = json.dumps(
            {
                "fmax": {"clk": {"achieved": 250.0, "constraint": 200.0}},
                "utilization": {
                    "ICESTORM_LC": {"used": 42, "available": 7680},
                    "ICESTORM_RAM": {"used": 1, "available": 32},
                },
                "critical_paths": [
                    {
                        "from": "posedge clk",
                        "to": "posedge clk",
                        "path": [
                            {
                                "type": "clk-to-q",
                                "delay": 0.5,
                                "from": {"cell": "a"},
                                "to": {"cell": "a"},
                            },
                            {
                                "type": "routing",
                                "delay": 1.0,
                                "from": {"cell": "a"},
                                "to": {"cell": "b"},
                            },
                            {
                                "type": "setup",
                                "delay": 0.25,
                                "from": {"cell": "b"},
                                "to": {"cell": "b"},
                            },
                        ],
                    }
                ],
            }
        )

        timing, utilization, metadata = parse_nextpnr_report(report)

        self.assertAlmostEqual(timing.wns_ns, 1.0)
        self.assertEqual(timing.critical_path_delay_ns, 4.0)
        self.assertEqual(timing.fmax_mhz, 250.0)
        self.assertEqual(utilization.lut_count, 42)
        self.assertEqual(utilization.bram_count, 1.0)
        self.assertIn("nextpnr_fmax", metadata)
        self.assertEqual(metadata["critical_path"]["cells"], ["a", "b"])
        self.assertEqual(metadata["critical_path"]["routing_delay_ns"], 1.0)

    def test_parse_nextpnr_report_uses_worst_slack_clock_domain(self) -> None:
        report = json.dumps(
            {
                "fmax": {
                    "fast_clk": {"achieved": 250.0, "constraint": 200.0},
                    "slow_clk": {"achieved": 125.0, "constraint": 100.0},
                },
                "utilization": {},
            }
        )

        timing, _, metadata = parse_nextpnr_report(report)

        self.assertEqual(timing.fmax_mhz, 250.0)
        self.assertEqual(timing.critical_path_delay_ns, 4.0)
        self.assertEqual(timing.wns_ns, 1.0)
        self.assertEqual(metadata["nextpnr_limiting_clock"], "fast_clk")

    def test_parse_nextpnr_report_uses_limiting_clock_critical_path(self) -> None:
        report = json.dumps(
            {
                "fmax": {
                    "fast_clk": {"achieved": 250.0, "constraint": 200.0},
                    "slow_clk": {"achieved": 125.0, "constraint": 100.0},
                },
                "utilization": {},
                "critical_paths": [
                    {
                        "from": "posedge slow_clk",
                        "to": "posedge slow_clk",
                        "path": [{"type": "logic", "delay": 1.0, "from": {"cell": "s"}}],
                    },
                    {
                        "from": "posedge fast_clk",
                        "to": "posedge fast_clk",
                        "path": [{"type": "logic", "delay": 2.0, "from": {"cell": "f"}}],
                    },
                ],
            }
        )

        _, _, metadata = parse_nextpnr_report(report)

        self.assertEqual(metadata["critical_path"]["clock"], "posedge fast_clk")
        self.assertEqual(metadata["critical_path"]["cells"], ["f"])

    def test_parse_yosys_netlist_counts_cells(self) -> None:
        netlist = json.dumps(
            {
                "modules": {
                    "top": {
                        "cells": {
                            "a": {"type": "SB_LUT4"},
                            "b": {"type": "SB_DFF"},
                            "c": {"type": "SB_DFFR"},
                            "d": {"type": "SB_CARRY"},
                        }
                    }
                }
            }
        )

        counts = parse_yosys_netlist(netlist, top_module="top")

        self.assertEqual(counts, {"lut_count": 1, "ff_count": 2, "carry_count": 1})

    def test_parse_nextpnr_log_routing_extracts_routing_pressure(self) -> None:
        log = """
        Info: Routing 782 arcs.
        Info:            |   (re-)routed arcs  |   delta    | remaining|       time spent     |
        Info:    IterCnt |  w/ripup   wo/ripup |  w/r  wo/r |      arcs| batch(sec) total(sec)|
        Info:       1000 |      168        815 |  168   815 |         3|       0.04       0.04|
        Info:       1002 |      168        818 |    0     3 |         0|       0.00       0.04|
        Info: Routing complete.
        """

        routing, metadata = parse_nextpnr_log_routing(log)

        self.assertEqual(routing.routing_overflow, 0.0)
        self.assertAlmostEqual(routing.congestion_score, 3 / 782)
        self.assertAlmostEqual(routing.wire_utilization, 168 / 782)
        self.assertEqual(metadata["nextpnr_routing"]["routed_arcs"], 782)
