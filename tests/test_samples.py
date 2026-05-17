import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.samples import write_graph_sample_manifest


def make_run(design_id: str, family: str, frequency: float) -> dict:
    return {
        "design_id": design_id,
        "target_clock_mhz": frequency,
        "metadata": {
            "design": {"family": family},
            "critical_path": {"cells": ["a", "b"]},
        },
        "timing": {"wns_ns": 1.0, "timing_met": True},
        "utilization": {
            "lut_count": 1,
            "ff_count": 2,
            "bram_count": 0,
            "dsp_count": None,
        },
    }


class SampleManifestTests(unittest.TestCase):
    def test_write_graph_sample_manifest_keeps_designs_in_one_split(self) -> None:
        rows = [
            make_run(design_id, family, frequency)
            for family in ["adder_tree", "fir_filter", "pipeline_chain"]
            for design_id in [f"{family}_a", f"{family}_b", f"{family}_c"]
            for frequency in [100.0, 200.0]
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            dataset_path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            for row in rows[::2]:
                Path(graph_dir, f"{row['design_id']}.json").write_text(
                    '{"design_id":"demo","node_ids":["a","b"],"node_features":[],"edge_index":[[],[]],"edge_features":[]}',
                    encoding="utf-8",
                )

            output = write_graph_sample_manifest(
                dataset_path,
                graph_dir,
                root / "samples.jsonl",
            )
            samples = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

        splits_by_design: dict[str, set[str]] = {}
        for sample in samples:
            splits_by_design.setdefault(sample["design_id"], set()).add(sample["split"])

        self.assertTrue(all(len(splits) == 1 for splits in splits_by_design.values()))
        self.assertEqual({sample["split"] for sample in samples}, {"train", "val", "test"})
        self.assertEqual(samples[0]["labels"]["critical_path_cells"], ["a", "b"])
        self.assertEqual(samples[0]["labels"]["critical_path_unmapped_cells"], [])
