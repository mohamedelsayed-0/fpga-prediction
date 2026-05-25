import json
import tempfile
import unittest
from pathlib import Path

from fpga_prediction.samples import write_graph_sample_manifest


def make_run(
    design_id: str,
    family: str,
    frequency: float,
    *,
    route_seed: int | None = None,
) -> dict:
    metadata = {
        "design": {"family": family},
        "critical_path": {"cells": ["a", "b"]},
    }
    if route_seed is not None:
        metadata["route_seed"] = route_seed
    return {
        "design_id": design_id,
        "target_clock_mhz": frequency,
        "metadata": metadata,
        "timing": {"wns_ns": 1.0, "timing_met": True},
        "utilization": {
            "lut_count": 1,
            "ff_count": 2,
            "bram_count": 0,
            "dsp_count": None,
        },
        "routing": {
            "congestion_score": 0.25,
            "routing_overflow": 0.0,
            "wire_utilization": 0.5,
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
        self.assertIsNone(samples[0]["labels"]["critical_path_delay_ns"])
        self.assertEqual(samples[0]["labels"]["congestion_score"], 0.25)
        self.assertEqual(samples[0]["graph_summary_features"]["node_count"], 0.0)

    def test_write_graph_sample_manifest_keeps_route_seed_in_sample_id(self) -> None:
        rows = [
            make_run("pipe_w8_s4", "pipeline_chain", 100.0, route_seed=1),
            make_run("pipe_w8_s4", "pipeline_chain", 100.0, route_seed=2),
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
            (graph_dir / "pipe_w8_s4.json").write_text(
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

        self.assertEqual(
            [sample["sample_id"] for sample in samples],
            ["pipe_w8_s4@100p0mhz@seed1", "pipe_w8_s4@100p0mhz@seed2"],
        )
        self.assertEqual([sample["route_seed"] for sample in samples], [1, 2])

    def test_write_graph_sample_manifest_supports_frequency_holdouts(self) -> None:
        rows = [
            make_run("a", "demo", frequency)
            for frequency in [100.0, 125.0, 200.0]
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
            (graph_dir / "a.json").write_text(
                '{"design_id":"demo","node_ids":["a","b"],"node_features":[],"edge_index":[[],[]],"edge_features":[]}',
                encoding="utf-8",
            )

            output = write_graph_sample_manifest(
                dataset_path,
                graph_dir,
                root / "samples.jsonl",
                split_strategy="frequency-holdout",
                graph_stage="pre-route",
                val_frequencies_mhz=[125.0],
                test_frequencies_mhz=[200.0],
            )
            samples = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual([sample["split"] for sample in samples], ["train", "val", "test"])
        self.assertTrue(all(sample["graph_stage"] == "pre-route" for sample in samples))

    def test_write_graph_sample_manifest_resolves_relative_graph_dirs(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            dataset_path.write_text(
                json.dumps(make_run("a", "demo", 100.0)) + "\n",
                encoding="utf-8",
            )
            (graph_dir / "a.json").write_text(
                '{"design_id":"demo","node_ids":["a","b"],"node_features":[],"edge_index":[[],[]],"edge_features":[]}',
                encoding="utf-8",
            )

            output = write_graph_sample_manifest(
                dataset_path,
                Path(root.name) / "graphs",
                root / "out" / "samples.jsonl",
            )
            sample = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(sample["graph_path"], "../graphs/a.json")

    def test_write_graph_sample_manifest_supports_strict_design_frequency_holdouts(self) -> None:
        rows = [
            make_run(design_id, "demo", frequency)
            for design_id in ["a", "b", "c"]
            for frequency in [100.0, 125.0, 200.0]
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
            for design_id in ["a", "b", "c"]:
                (graph_dir / f"{design_id}.json").write_text(
                    '{"design_id":"demo","node_ids":["a","b"],"node_features":[],"edge_index":[[],[]],"edge_features":[]}',
                    encoding="utf-8",
                )

            output = write_graph_sample_manifest(
                dataset_path,
                graph_dir,
                root / "samples.jsonl",
                split_strategy="design-frequency-holdout",
                val_frequencies_mhz=[125.0],
                test_frequencies_mhz=[200.0],
            )
            samples = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(samples), 3)
        self.assertEqual({sample["split"] for sample in samples}, {"train", "val", "test"})

    def test_write_graph_sample_manifest_rejects_missing_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            dataset_path.write_text(
                json.dumps(make_run("a", "demo", 100.0)) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Missing graph for sample 'a@100p0mhz'"):
                write_graph_sample_manifest(dataset_path, graph_dir, root / "samples.jsonl")

    def test_write_graph_sample_manifest_rejects_missing_timing_labels(self) -> None:
        row = make_run("a", "demo", 100.0)
        row["timing"]["wns_ns"] = None

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_path = root / "runs.jsonl"
            graph_dir = root / "graphs"
            graph_dir.mkdir()
            dataset_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            (graph_dir / "a.json").write_text(
                '{"design_id":"demo","node_ids":["a","b"],"node_features":[],"edge_index":[[],[]],"edge_features":[]}',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Missing timing labels for design 'a'"):
                write_graph_sample_manifest(dataset_path, graph_dir, root / "samples.jsonl")
