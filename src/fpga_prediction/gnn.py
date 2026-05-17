from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GraphSample:
    design_id: str
    split: str
    node_features: Tensor
    edge_index: Tensor
    global_features: Tensor
    wns_ns: Tensor
    timing_met: Tensor


@dataclass(frozen=True)
class TrainingStats:
    global_mean: Tensor
    global_std: Tensor
    wns_mean: Tensor
    wns_std: Tensor


class GraphTimingNet(nn.Module):
    def __init__(
        self,
        *,
        node_feature_count: int,
        global_feature_count: int,
        hidden_dim: int = 32,
        message_passing_steps: int = 2,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Linear(node_feature_count, hidden_dim)
        self.self_layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(message_passing_steps)
        )
        self.neighbor_layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(message_passing_steps)
        )
        readout_dim = hidden_dim + global_feature_count
        self.wns_head = nn.Linear(readout_dim, 1)
        self.timing_head = nn.Linear(readout_dim, 1)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        global_features: Tensor,
    ) -> tuple[Tensor, Tensor]:
        hidden = F.relu(self.node_encoder(node_features))
        for self_layer, neighbor_layer in zip(self.self_layers, self.neighbor_layers):
            neighbors = _mean_neighbor_features(hidden, edge_index)
            hidden = F.relu(self_layer(hidden) + neighbor_layer(neighbors))

        graph_embedding = hidden.mean(dim=0)
        readout = torch.cat([graph_embedding, global_features], dim=0)
        return self.wns_head(readout).squeeze(-1), self.timing_head(readout).squeeze(-1)


def load_graph_samples(sample_manifest_path: str | Path) -> list[GraphSample]:
    manifest_path = Path(sample_manifest_path)
    samples = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        graph = json.loads(
            (manifest_path.parent / row["graph_path"]).read_text(encoding="utf-8")
        )
        edge_index = torch.tensor(graph["edge_index"], dtype=torch.long)
        if edge_index.numel() == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        samples.append(
            GraphSample(
                design_id=row["design_id"],
                split=row["split"],
                node_features=torch.tensor(graph["node_features"], dtype=torch.float32),
                edge_index=edge_index,
                global_features=torch.tensor(
                    _global_features(row),
                    dtype=torch.float32,
                ),
                wns_ns=torch.tensor(row["labels"]["wns_ns"], dtype=torch.float32),
                timing_met=torch.tensor(
                    float(row["labels"]["timing_met"]),
                    dtype=torch.float32,
                ),
            )
        )
    return samples


def train_and_evaluate_gnn(
    sample_manifest_path: str | Path,
    *,
    hidden_dim: int = 32,
    message_passing_steps: int = 2,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    seed: int = 0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    samples = load_graph_samples(sample_manifest_path)
    if not samples:
        raise ValueError("Need at least one graph sample.")

    split_samples = {
        split: [sample for sample in samples if sample.split == split]
        for split in ("train", "val", "test")
    }
    if not split_samples["train"]:
        raise ValueError("Need at least one training sample.")
    stats = _fit_training_stats(split_samples["train"])

    model = GraphTimingNet(
        node_feature_count=samples[0].node_features.shape[1],
        global_feature_count=samples[0].global_features.shape[0],
        hidden_dim=hidden_dim,
        message_passing_steps=message_passing_steps,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for _ in range(epochs):
        model.train()
        for sample in split_samples["train"]:
            optimizer.zero_grad()
            wns_pred, timing_logit = model(
                sample.node_features,
                sample.edge_index,
                _normalize_global_features(sample.global_features, stats),
            )
            normalized_wns = _normalize_wns(sample.wns_ns, stats)
            loss = F.mse_loss(
                wns_pred,
                normalized_wns,
            ) + F.binary_cross_entropy_with_logits(timing_logit, sample.timing_met)
            loss.backward()
            optimizer.step()

    return {
        "rows": len(samples),
        "designs": len({sample.design_id for sample in samples}),
        "epochs": epochs,
        "hidden_dim": hidden_dim,
        "message_passing_steps": message_passing_steps,
        "splits": {
            split: _evaluate_split(model, rows, stats=stats)
            for split, rows in split_samples.items()
        },
    }


def _mean_neighbor_features(hidden: Tensor, edge_index: Tensor) -> Tensor:
    if edge_index.numel() == 0:
        return torch.zeros_like(hidden)

    sources, targets = edge_index
    aggregate = torch.zeros_like(hidden)
    aggregate.index_add_(0, targets, hidden[sources])

    degree = torch.zeros(hidden.shape[0], dtype=hidden.dtype, device=hidden.device)
    degree.index_add_(0, targets, torch.ones_like(targets, dtype=hidden.dtype))
    return aggregate / degree.clamp_min(1).unsqueeze(-1)


def _evaluate_split(
    model: GraphTimingNet,
    samples: list[GraphSample],
    *,
    stats: TrainingStats,
) -> dict[str, Any]:
    if not samples:
        return {"rows": 0, "mae": None, "accuracy": None}

    model.eval()
    absolute_errors = []
    correct = []
    with torch.no_grad():
        for sample in samples:
            wns_pred, timing_logit = model(
                sample.node_features,
                sample.edge_index,
                _normalize_global_features(sample.global_features, stats),
            )
            absolute_errors.append(
                float(torch.abs(_denormalize_wns(wns_pred, stats) - sample.wns_ns))
            )
            timing_pred = float(torch.sigmoid(timing_logit) >= 0.5)
            correct.append(timing_pred == float(sample.timing_met))

    return {
        "rows": len(samples),
        "mae": mean(absolute_errors),
        "accuracy": mean(correct),
    }


def _global_features(row: dict[str, Any]) -> list[float]:
    features = row["global_features"]
    return [
        float(row["target_clock_mhz"]),
        _as_float(features.get("lut_count")),
        _as_float(features.get("ff_count")),
        _as_float(features.get("bram_count")),
        _as_float(features.get("dsp_count")),
    ]


def _as_float(value: Any) -> float:
    return 0.0 if value is None else float(value)


def _fit_training_stats(samples: list[GraphSample]) -> TrainingStats:
    global_features = torch.stack([sample.global_features for sample in samples])
    wns_values = torch.stack([sample.wns_ns for sample in samples])
    global_std = global_features.std(dim=0, unbiased=False).clamp_min(1e-6)
    wns_std = wns_values.std(unbiased=False).clamp_min(1e-6)
    return TrainingStats(
        global_mean=global_features.mean(dim=0),
        global_std=global_std,
        wns_mean=wns_values.mean(),
        wns_std=wns_std,
    )


def _normalize_global_features(features: Tensor, stats: TrainingStats) -> Tensor:
    return (features - stats.global_mean) / stats.global_std


def _normalize_wns(wns_ns: Tensor, stats: TrainingStats) -> Tensor:
    return (wns_ns - stats.wns_mean) / stats.wns_std


def _denormalize_wns(wns_ns: Tensor, stats: TrainingStats) -> Tensor:
    return (wns_ns * stats.wns_std) + stats.wns_mean
