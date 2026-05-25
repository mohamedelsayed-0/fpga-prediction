from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv, global_mean_pool

from .graph import GRAPH_SUMMARY_FEATURE_NAMES, summarize_graph, vectorize_graph

MODEL_VARIANTS = ("gnn", "summary-only", "hybrid", "residual-hybrid")
ROUTING_REGRESSION_TARGETS = (
    "congestion_score",
    "routing_overflow",
    "wire_utilization",
)
REGRESSION_TARGETS = ("wns", "delay") + ROUTING_REGRESSION_TARGETS


@dataclass(frozen=True)
class GraphSample:
    sample_id: str
    design_id: str
    split: str
    target_clock_mhz: float
    node_ids: list[str]
    node_feature_names: list[str]
    edge_feature_names: list[str]
    node_features: Tensor
    edge_index: Tensor
    edge_features: Tensor
    global_features: Tensor
    graph_summary_features: Tensor
    wns_ns: Tensor
    critical_path_delay_ns: Tensor
    congestion_score: Tensor
    routing_overflow: Tensor
    wire_utilization: Tensor
    timing_met: Tensor
    critical_path_mask: Tensor


@dataclass(frozen=True)
class TrainingStats:
    global_mean: Tensor
    global_std: Tensor
    summary_mean: Tensor
    summary_std: Tensor
    target_mean: Tensor
    target_std: Tensor


class GraphTimingNet(nn.Module):
    def __init__(
        self,
        *,
        node_feature_count: int,
        edge_feature_count: int,
        global_feature_count: int,
        summary_feature_count: int = 0,
        hidden_dim: int = 32,
        message_passing_steps: int = 2,
        model_variant: str = "gnn",
    ) -> None:
        super().__init__()
        _validate_model_variant(model_variant)
        self.model_variant = model_variant
        self.node_feature_count = node_feature_count
        self.edge_feature_count = edge_feature_count
        self.global_feature_count = global_feature_count
        self.summary_feature_count = summary_feature_count
        self.hidden_dim = hidden_dim
        self.message_passing_steps = message_passing_steps
        self.node_encoder = nn.Linear(node_feature_count, hidden_dim)
        self.convs = nn.ModuleList(
            GINEConv(
                nn=nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                ),
                edge_dim=edge_feature_count,
            )
            for _ in range(message_passing_steps)
        )
        base_readout_dim = hidden_dim + global_feature_count
        summary_readout_dim = global_feature_count + summary_feature_count
        if model_variant == "gnn":
            readout_dim = hidden_dim + global_feature_count
        elif model_variant == "summary-only":
            readout_dim = global_feature_count + summary_feature_count
        elif model_variant == "residual-hybrid":
            readout_dim = None
        else:
            readout_dim = hidden_dim + global_feature_count + summary_feature_count
        if model_variant == "residual-hybrid":
            self.base_wns_head = nn.Linear(base_readout_dim, 1)
            self.base_timing_head = nn.Linear(base_readout_dim, 1)
            self.residual_wns_head = nn.Linear(summary_readout_dim, 1)
            self.residual_timing_head = nn.Linear(summary_readout_dim, 1)
            self.wns_gate = nn.Linear(base_readout_dim + summary_feature_count, 1)
            self.timing_gate = nn.Linear(base_readout_dim + summary_feature_count, 1)
            nn.init.zeros_(self.residual_wns_head.weight)
            nn.init.zeros_(self.residual_wns_head.bias)
            nn.init.zeros_(self.residual_timing_head.weight)
            nn.init.zeros_(self.residual_timing_head.bias)
        else:
            assert readout_dim is not None
            self.wns_head = nn.Linear(readout_dim, 1)
            self.timing_head = nn.Linear(readout_dim, 1)
        self.critical_path_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        global_features: Tensor,
        graph_summary_features: Tensor | None = None,
        batch: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        hidden = F.relu(self.node_encoder(node_features))
        for conv in self.convs:
            hidden = F.relu(conv(hidden, edge_index, edge_features))

        if batch is None:
            batch = torch.zeros(
                hidden.shape[0],
                dtype=torch.long,
                device=hidden.device,
            )
        graph_embedding = global_mean_pool(hidden, batch)
        if global_features.ndim == 1:
            global_features = global_features.unsqueeze(0)
        if graph_summary_features is None:
            graph_summary_features = torch.empty(
                (global_features.shape[0], 0),
                dtype=global_features.dtype,
                device=global_features.device,
            )
        elif graph_summary_features.ndim == 1:
            graph_summary_features = graph_summary_features.unsqueeze(0)
        base_readout = torch.cat([graph_embedding, global_features], dim=-1)
        summary_readout = torch.cat([global_features, graph_summary_features], dim=-1)
        if self.model_variant == "gnn":
            readout = torch.cat([graph_embedding, global_features], dim=-1)
        elif self.model_variant == "summary-only":
            readout = torch.cat([global_features, graph_summary_features], dim=-1)
        elif self.model_variant == "residual-hybrid":
            gate_input = torch.cat([base_readout, graph_summary_features], dim=-1)
            wns_pred = self.base_wns_head(base_readout) + torch.sigmoid(
                self.wns_gate(gate_input)
            ) * self.residual_wns_head(summary_readout)
            timing_logit = self.base_timing_head(base_readout) + torch.sigmoid(
                self.timing_gate(gate_input)
            ) * self.residual_timing_head(summary_readout)
        else:
            readout = torch.cat(
                [graph_embedding, global_features, graph_summary_features],
                dim=-1,
            )
        if self.model_variant != "residual-hybrid":
            wns_pred = self.wns_head(readout)
            timing_logit = self.timing_head(readout)
        wns_pred = wns_pred.squeeze(-1)
        timing_logit = timing_logit.squeeze(-1)
        critical_path_logits = self.critical_path_head(hidden).squeeze(-1)
        if wns_pred.numel() == 1:
            return wns_pred.squeeze(0), timing_logit.squeeze(0), critical_path_logits
        return wns_pred, timing_logit, critical_path_logits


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
        node_ids, node_features, edge_index, edge_features = _graph_tensors(graph)
        critical_path_cells = set(row["labels"].get("critical_path_cells", []))
        samples.append(
            GraphSample(
                sample_id=row.get("sample_id", row["design_id"]),
                design_id=row["design_id"],
                split=row["split"],
                target_clock_mhz=float(row["target_clock_mhz"]),
                node_ids=list(node_ids),
                node_feature_names=list(graph.get("node_feature_names", [])),
                edge_feature_names=list(graph.get("edge_feature_names", [])),
                node_features=node_features,
                edge_index=edge_index,
                edge_features=edge_features,
                global_features=torch.tensor(
                    _global_features(row),
                    dtype=torch.float32,
                ),
                graph_summary_features=torch.tensor(
                    _graph_summary_features(row, graph),
                    dtype=torch.float32,
                ),
                wns_ns=torch.tensor(row["labels"]["wns_ns"], dtype=torch.float32),
                critical_path_delay_ns=torch.tensor(
                    _critical_path_delay(row),
                    dtype=torch.float32,
                ),
                congestion_score=torch.tensor(
                    _optional_label(row, "congestion_score"),
                    dtype=torch.float32,
                ),
                routing_overflow=torch.tensor(
                    _optional_label(row, "routing_overflow"),
                    dtype=torch.float32,
                ),
                wire_utilization=torch.tensor(
                    _optional_label(row, "wire_utilization"),
                    dtype=torch.float32,
                ),
                timing_met=torch.tensor(
                    float(row["labels"]["timing_met"]),
                    dtype=torch.float32,
                ),
                critical_path_mask=torch.tensor(
                    [float(node_id in critical_path_cells) for node_id in node_ids],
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
    critical_path_loss_weight: float = 0.1,
    regression_target: str = "wns",
    model_variant: str = "gnn",
    patience: int | None = None,
    seed: int = 0,
    model_output_path: str | Path | None = None,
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
    _validate_regression_target(regression_target)
    _validate_model_variant(model_variant)
    stats = _fit_training_stats(split_samples["train"], regression_target=regression_target)
    critical_path_pos_weight = _critical_path_pos_weight(split_samples["train"])

    model, training_summary = _train_model(
        split_samples["train"],
        validation_samples=split_samples["val"],
        stats=stats,
        hidden_dim=hidden_dim,
        message_passing_steps=message_passing_steps,
        epochs=epochs,
        learning_rate=learning_rate,
        critical_path_loss_weight=critical_path_loss_weight,
        critical_path_pos_weight=critical_path_pos_weight,
        regression_target=regression_target,
        model_variant=model_variant,
        patience=patience,
    )

    metrics = {
        "rows": len(samples),
        "designs": len({sample.design_id for sample in samples}),
        "epochs": epochs,
        "hidden_dim": hidden_dim,
        "message_passing_steps": message_passing_steps,
        "critical_path_loss_weight": critical_path_loss_weight,
        "regression_target": regression_target,
        "model_variant": model_variant,
        **training_summary,
        "splits": {
            split: _evaluate_split(
                model,
                rows,
                stats=stats,
                regression_target=regression_target,
            )
            for split, rows in split_samples.items()
        },
    }
    if model_output_path is not None:
        _save_model_bundle(
            model_output_path,
            model=model,
            stats=stats,
            metrics=metrics,
            hidden_dim=hidden_dim,
            message_passing_steps=message_passing_steps,
            regression_target=regression_target,
            model_variant=model_variant,
            node_feature_names=split_samples["train"][0].node_feature_names,
            edge_feature_names=split_samples["train"][0].edge_feature_names,
        )
    return metrics


def predict_gnn(
    model_path: str | Path,
    sample_manifest_path: str | Path,
) -> dict[str, Any]:
    bundle = _load_model_bundle(model_path)
    model = bundle["model"]
    stats = bundle["stats"]
    regression_target = bundle["regression_target"]
    samples = load_graph_samples(sample_manifest_path)

    with torch.no_grad():
        predictions = [
            _predict_sample(
                model,
                sample,
                stats=stats,
                regression_target=regression_target,
            )
            for sample in samples
        ]

    return {
        "rows": len(samples),
        "model": {
            "regression_target": regression_target,
            "model_variant": bundle["model_variant"],
            "hidden_dim": bundle["hidden_dim"],
            "message_passing_steps": bundle["message_passing_steps"],
        },
        "predictions": predictions,
    }


def predict_gnn_graph(
    model_path: str | Path,
    graph_path: str | Path,
    *,
    target_clock_mhz: float,
    lut_count: float = 0.0,
    ff_count: float = 0.0,
    bram_count: float = 0.0,
    dsp_count: float = 0.0,
    sample_id: str | None = None,
    design_id: str | None = None,
) -> dict[str, Any]:
    bundle = _load_model_bundle(model_path)
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    graph = _vectorize_graph_for_bundle(bundle, graph)
    _validate_graph_bundle_compatibility(bundle, graph)
    node_ids, node_features, edge_index, edge_features = _graph_tensors(graph)
    resolved_design_id = design_id or str(graph.get("design_id", Path(graph_path).stem))
    sample = GraphSample(
        sample_id=sample_id or resolved_design_id,
        design_id=resolved_design_id,
        split="predict",
        target_clock_mhz=float(target_clock_mhz),
        node_ids=list(node_ids),
        node_feature_names=list(graph.get("node_feature_names", [])),
        edge_feature_names=list(graph.get("edge_feature_names", [])),
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        global_features=torch.tensor(
            [
                float(target_clock_mhz),
                float(lut_count),
                float(ff_count),
                float(bram_count),
                float(dsp_count),
            ],
            dtype=torch.float32,
        ),
        graph_summary_features=torch.tensor(
            _graph_summary_features({}, graph),
            dtype=torch.float32,
        ),
        wns_ns=torch.tensor(0.0, dtype=torch.float32),
        critical_path_delay_ns=torch.tensor(0.0, dtype=torch.float32),
        congestion_score=torch.tensor(0.0, dtype=torch.float32),
        routing_overflow=torch.tensor(0.0, dtype=torch.float32),
        wire_utilization=torch.tensor(0.0, dtype=torch.float32),
        timing_met=torch.tensor(0.0, dtype=torch.float32),
        critical_path_mask=torch.zeros(len(node_ids), dtype=torch.float32),
    )

    with torch.no_grad():
        prediction = _predict_sample(
            bundle["model"],
            sample,
            stats=bundle["stats"],
            regression_target=bundle["regression_target"],
            include_actual=False,
        )

    return {
        "model": {
            "regression_target": bundle["regression_target"],
            "model_variant": bundle["model_variant"],
            "hidden_dim": bundle["hidden_dim"],
            "message_passing_steps": bundle["message_passing_steps"],
        },
        "prediction": prediction,
    }


def train_and_evaluate_gnn_cross_frequency(
    sample_manifest_path: str | Path,
    *,
    train_frequencies_mhz: list[float],
    test_frequencies_mhz: list[float],
    hidden_dim: int = 32,
    message_passing_steps: int = 2,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    critical_path_loss_weight: float = 0.1,
    regression_target: str = "wns",
    model_variant: str = "gnn",
    patience: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    samples = load_graph_samples(sample_manifest_path)
    train_samples = [
        sample for sample in samples if sample.target_clock_mhz in train_frequencies_mhz
    ]
    test_samples = [
        sample for sample in samples if sample.target_clock_mhz in test_frequencies_mhz
    ]
    if not train_samples:
        raise ValueError("Need at least one training sample.")
    if not test_samples:
        raise ValueError("Need at least one test sample.")

    _validate_regression_target(regression_target)
    _validate_model_variant(model_variant)
    stats = _fit_training_stats(train_samples, regression_target=regression_target)
    critical_path_pos_weight = _critical_path_pos_weight(train_samples)
    model, training_summary = _train_model(
        train_samples,
        validation_samples=[],
        stats=stats,
        hidden_dim=hidden_dim,
        message_passing_steps=message_passing_steps,
        epochs=epochs,
        learning_rate=learning_rate,
        critical_path_loss_weight=critical_path_loss_weight,
        critical_path_pos_weight=critical_path_pos_weight,
        regression_target=regression_target,
        model_variant=model_variant,
        patience=patience,
    )
    return {
        "rows": len(samples),
        "designs": len({sample.design_id for sample in samples}),
        "train_frequencies_mhz": sorted(float(freq) for freq in train_frequencies_mhz),
        "test_frequencies_mhz": sorted(float(freq) for freq in test_frequencies_mhz),
        "hidden_dim": hidden_dim,
        "message_passing_steps": message_passing_steps,
        "critical_path_loss_weight": critical_path_loss_weight,
        "regression_target": regression_target,
        "model_variant": model_variant,
        **training_summary,
        "train": _evaluate_split(
            model,
            train_samples,
            stats=stats,
            regression_target=regression_target,
        ),
        "test": _evaluate_split(
            model,
            test_samples,
            stats=stats,
            regression_target=regression_target,
        ),
    }


def _train_model(
    training_samples: list[GraphSample],
    *,
    validation_samples: list[GraphSample],
    stats: TrainingStats,
    hidden_dim: int,
    message_passing_steps: int,
    epochs: int,
    learning_rate: float,
    critical_path_loss_weight: float,
    critical_path_pos_weight: Tensor,
    regression_target: str,
    model_variant: str,
    patience: int | None,
) -> tuple[GraphTimingNet, dict[str, int | None]]:
    model = GraphTimingNet(
        node_feature_count=training_samples[0].node_features.shape[1],
        edge_feature_count=training_samples[0].edge_features.shape[1],
        global_feature_count=training_samples[0].global_features.shape[0],
        summary_feature_count=training_samples[0].graph_summary_features.shape[0],
        hidden_dim=hidden_dim,
        message_passing_steps=message_passing_steps,
        model_variant=model_variant,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_epoch: int | None = None
    best_val_mae: float | None = None
    best_state: dict[str, Tensor] | None = None
    stale_epochs = 0
    epochs_trained = 0

    for epoch in range(epochs):
        model.train()
        for sample in training_samples:
            optimizer.zero_grad()
            wns_pred, timing_logit, critical_path_logits = model(
                sample.node_features,
                sample.edge_index,
                sample.edge_features,
                _normalize_global_features(sample.global_features, stats),
                _normalize_summary_features(sample.graph_summary_features, stats),
            )
            normalized_target = _normalize_target(
                _sample_regression_target(sample, regression_target),
                stats,
            )
            loss = F.mse_loss(
                wns_pred,
                normalized_target,
            ) + F.binary_cross_entropy_with_logits(timing_logit, sample.timing_met)
            if sample.critical_path_mask.any():
                loss = loss + critical_path_loss_weight * F.binary_cross_entropy_with_logits(
                    critical_path_logits,
                    sample.critical_path_mask,
                    pos_weight=critical_path_pos_weight,
                )
            loss.backward()
            optimizer.step()
        epochs_trained = epoch + 1

        if not validation_samples:
            continue
        val_metrics = _evaluate_split(
            model,
            validation_samples,
            stats=stats,
            regression_target=regression_target,
        )
        val_mae = val_metrics["mae"]
        if best_val_mae is None or val_mae < best_val_mae:
            best_epoch = epoch + 1
            best_val_mae = val_mae
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience is not None and stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "epochs": epochs,
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
    }


def _evaluate_split(
    model: GraphTimingNet,
    samples: list[GraphSample],
    *,
    stats: TrainingStats,
    regression_target: str = "wns",
) -> dict[str, Any]:
    if not samples:
        return {"rows": 0, "mae": None, "rmse": None, "r2": None, "accuracy": None}

    model.eval()
    predictions = []
    actuals = []
    correct = []
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    with torch.no_grad():
        for sample in samples:
            prediction = _raw_prediction(
                model,
                sample,
                stats=stats,
                regression_target=regression_target,
            )
            actual = float(_sample_regression_target(sample, regression_target))
            predicted = prediction["predicted_regression_value"]
            actuals.append(actual)
            predictions.append(predicted)
            timing_pred = float(prediction["predicted_timing_met"])
            correct.append(timing_pred == float(sample.timing_met))
            path_pred = prediction["critical_path_probabilities"] >= 0.5
            path_true = sample.critical_path_mask.bool()
            true_positives += int((path_pred & path_true).sum())
            false_positives += int((path_pred & ~path_true).sum())
            false_negatives += int((~path_pred & path_true).sum())

    return {
        "rows": len(samples),
        "mae": mean(
            abs(predicted - actual)
            for predicted, actual in zip(predictions, actuals)
        ),
        "rmse": (
            mean(
                (predicted - actual) ** 2
                for predicted, actual in zip(predictions, actuals)
            )
            ** 0.5
        ),
        "r2": _r2_score(actuals, predictions),
        "accuracy": mean(correct),
        "critical_path_f1": _f1_score(true_positives, false_positives, false_negatives),
    }


def _predict_sample(
    model: GraphTimingNet,
    sample: GraphSample,
    *,
    stats: TrainingStats,
    regression_target: str,
    include_actual: bool = True,
) -> dict[str, Any]:
    raw = _raw_prediction(
        model,
        sample,
        stats=stats,
        regression_target=regression_target,
    )
    path_probabilities = raw["critical_path_probabilities"].tolist()
    predicted_path_cells = [
        node_id
        for node_id, probability in zip(sample.node_ids, path_probabilities, strict=True)
        if probability >= 0.5
    ]
    prediction = {
        "sample_id": sample.sample_id,
        "design_id": sample.design_id,
        "target_clock_mhz": sample.target_clock_mhz,
        "regression_target": raw["regression_target"],
        "predicted_regression_value": raw["predicted_regression_value"],
        "timing_probability": raw["timing_probability"],
        "predicted_timing_met": raw["predicted_timing_met"],
        "predicted_critical_path_cells": predicted_path_cells,
    }
    if raw["predicted_wns_ns"] is not None:
        prediction["predicted_wns_ns"] = raw["predicted_wns_ns"]
    if raw["predicted_delay_ns"] is not None:
        prediction["predicted_delay_ns"] = raw["predicted_delay_ns"]
    if raw["regression_target"] in ROUTING_REGRESSION_TARGETS:
        prediction[f"predicted_{raw['regression_target']}"] = raw[
            "predicted_regression_value"
        ]
    if include_actual:
        actual_target = _sample_regression_target(sample, regression_target)
        prediction["actual"] = {
            "wns_ns": float(sample.wns_ns),
            "critical_path_delay_ns": float(sample.critical_path_delay_ns),
            "regression_target": regression_target,
            "regression_value": float(actual_target),
            "timing_met": bool(sample.timing_met),
        }
        if regression_target in ROUTING_REGRESSION_TARGETS:
            prediction["actual"][regression_target] = float(actual_target)
    return prediction


def _raw_prediction(
    model: GraphTimingNet,
    sample: GraphSample,
    *,
    stats: TrainingStats,
    regression_target: str,
) -> dict[str, Any]:
    wns_pred, timing_logit, critical_path_logits = model(
        sample.node_features,
        sample.edge_index,
        sample.edge_features,
        _normalize_global_features(sample.global_features, stats),
        _normalize_summary_features(sample.graph_summary_features, stats),
    )
    predicted_target = _denormalize_target(wns_pred, stats)
    predicted_wns = None
    predicted_delay = None
    if regression_target in {"wns", "delay"}:
        predicted_wns = _predicted_wns(
            wns_pred,
            sample,
            stats=stats,
            regression_target=regression_target,
        )
        predicted_delay = _predicted_delay(
            wns_pred,
            sample,
            stats=stats,
            regression_target=regression_target,
        )
    timing_probability = torch.sigmoid(timing_logit)
    return {
        "regression_target": regression_target,
        "predicted_regression_value": float(predicted_target),
        "predicted_wns_ns": float(predicted_wns) if predicted_wns is not None else None,
        "predicted_delay_ns": (
            float(predicted_delay) if predicted_delay is not None else None
        ),
        "timing_probability": float(timing_probability),
        "predicted_timing_met": bool(timing_probability >= 0.5),
        "critical_path_probabilities": torch.sigmoid(critical_path_logits),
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


def _graph_tensors(graph: dict[str, Any]) -> tuple[list[str], Tensor, Tensor, Tensor]:
    node_ids = list(graph["node_ids"])
    edge_index = torch.tensor(graph["edge_index"], dtype=torch.long)
    if edge_index.numel() == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_features = torch.tensor(graph["edge_features"], dtype=torch.float32)
    if edge_features.numel() == 0:
        edge_features = torch.empty(
            (0, _edge_feature_count(graph)),
            dtype=torch.float32,
        )
    return (
        node_ids,
        torch.tensor(graph["node_features"], dtype=torch.float32),
        edge_index,
        edge_features,
    )


def _graph_summary_features(row: dict[str, Any], graph: dict[str, Any]) -> list[float]:
    features = row.get("graph_summary_features") or summarize_graph(graph)
    return [_as_float(features.get(name)) for name in GRAPH_SUMMARY_FEATURE_NAMES]


def _edge_feature_count(graph: dict[str, Any]) -> int:
    if graph["edge_features"]:
        return len(graph["edge_features"][0])
    return 1


def _critical_path_delay(row: dict[str, Any]) -> float:
    value = row["labels"].get("critical_path_delay_ns")
    if value is None:
        value = (1000.0 / float(row["target_clock_mhz"])) - float(
            row["labels"]["wns_ns"]
        )
    return float(value)


def _optional_label(row: dict[str, Any], label: str) -> float:
    value = row["labels"].get(label)
    if value is None:
        return float("nan")
    return float(value)


def _as_float(value: Any) -> float:
    return 0.0 if value is None else float(value)


def _fit_training_stats(
    samples: list[GraphSample],
    *,
    regression_target: str = "wns",
) -> TrainingStats:
    global_features = torch.stack([sample.global_features for sample in samples])
    summary_features = torch.stack([sample.graph_summary_features for sample in samples])
    target_values = torch.stack(
        [_sample_regression_target(sample, regression_target) for sample in samples]
    )
    global_std = global_features.std(dim=0, unbiased=False).clamp_min(1e-6)
    summary_std = summary_features.std(dim=0, unbiased=False).clamp_min(1e-6)
    target_std = target_values.std(unbiased=False).clamp_min(1e-6)
    return TrainingStats(
        global_mean=global_features.mean(dim=0),
        global_std=global_std,
        summary_mean=summary_features.mean(dim=0),
        summary_std=summary_std,
        target_mean=target_values.mean(),
        target_std=target_std,
    )


def _critical_path_pos_weight(samples: list[GraphSample]) -> Tensor:
    positives = sum(float(sample.critical_path_mask.sum()) for sample in samples)
    total = sum(sample.critical_path_mask.numel() for sample in samples)
    if positives == 0:
        return torch.tensor(1.0, dtype=torch.float32)
    negatives = total - positives
    return torch.tensor(negatives / positives, dtype=torch.float32)


def _f1_score(true_positives: int, false_positives: int, false_negatives: int) -> float | None:
    denominator = (2 * true_positives) + false_positives + false_negatives
    if denominator == 0:
        return None
    return (2 * true_positives) / denominator


def _r2_score(actuals: list[float], predictions: list[float]) -> float | None:
    if len(actuals) < 2:
        return None
    actual_mean = mean(actuals)
    total_sum_squares = sum((actual - actual_mean) ** 2 for actual in actuals)
    if total_sum_squares == 0:
        return None
    residual_sum_squares = sum(
        (actual - predicted) ** 2
        for actual, predicted in zip(actuals, predictions)
    )
    return 1.0 - (residual_sum_squares / total_sum_squares)


def _normalize_global_features(features: Tensor, stats: TrainingStats) -> Tensor:
    return (features - stats.global_mean) / stats.global_std


def _normalize_summary_features(features: Tensor, stats: TrainingStats) -> Tensor:
    return (features - stats.summary_mean) / stats.summary_std


def _normalize_target(target: Tensor, stats: TrainingStats) -> Tensor:
    return (target - stats.target_mean) / stats.target_std


def _denormalize_target(target: Tensor, stats: TrainingStats) -> Tensor:
    return (target * stats.target_std) + stats.target_mean


def _sample_regression_target(sample: GraphSample, regression_target: str) -> Tensor:
    if regression_target == "wns":
        return sample.wns_ns
    if regression_target == "delay":
        return sample.critical_path_delay_ns
    if regression_target in ROUTING_REGRESSION_TARGETS:
        target = getattr(sample, regression_target)
        if torch.isnan(target):
            raise ValueError(
                f"Sample '{sample.sample_id}' is missing regression target "
                f"'{regression_target}'."
            )
        return target
    raise ValueError(f"Unsupported regression target: {regression_target}")


def _predicted_wns(
    prediction: Tensor,
    sample: GraphSample,
    *,
    stats: TrainingStats,
    regression_target: str,
) -> Tensor:
    denormalized = _denormalize_target(prediction, stats)
    if regression_target == "wns":
        return denormalized
    if regression_target == "delay":
        return torch.tensor(1000.0 / sample.target_clock_mhz) - denormalized
    raise ValueError(f"Unsupported regression target: {regression_target}")


def _predicted_delay(
    prediction: Tensor,
    sample: GraphSample,
    *,
    stats: TrainingStats,
    regression_target: str,
) -> Tensor:
    denormalized = _denormalize_target(prediction, stats)
    if regression_target == "delay":
        return denormalized
    if regression_target == "wns":
        return torch.tensor(1000.0 / sample.target_clock_mhz) - denormalized
    raise ValueError(f"Unsupported regression target: {regression_target}")


def _save_model_bundle(
    path: str | Path,
    *,
    model: GraphTimingNet,
    stats: TrainingStats,
    metrics: dict[str, Any],
    hidden_dim: int,
    message_passing_steps: int,
    regression_target: str,
    model_variant: str,
    node_feature_names: list[str],
    edge_feature_names: list[str],
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "stats": stats,
            "metrics": metrics,
            "node_feature_count": model.node_feature_count,
            "edge_feature_count": model.edge_feature_count,
            "global_feature_count": int(stats.global_mean.shape[0]),
            "summary_feature_count": int(stats.summary_mean.shape[0]),
            "hidden_dim": hidden_dim,
            "message_passing_steps": message_passing_steps,
            "regression_target": regression_target,
            "model_variant": model_variant,
            "node_feature_names": node_feature_names,
            "edge_feature_names": edge_feature_names,
        },
        output_path,
    )


def _load_model_bundle(path: str | Path) -> dict[str, Any]:
    bundle = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = GraphTimingNet(
        node_feature_count=int(bundle["node_feature_count"]),
        edge_feature_count=int(bundle["edge_feature_count"]),
        global_feature_count=int(bundle["global_feature_count"]),
        summary_feature_count=int(bundle["summary_feature_count"]),
        hidden_dim=int(bundle["hidden_dim"]),
        message_passing_steps=int(bundle["message_passing_steps"]),
        model_variant=bundle["model_variant"],
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return bundle | {"model": model}


def _vectorize_graph_for_bundle(bundle: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    if "node_features" in graph:
        return graph
    if "nodes" not in graph or "edges" not in graph:
        raise ValueError("Graph must be either raw cell graph JSON or vectorized graph JSON.")

    schema = _graph_schema_from_bundle(bundle)
    unknown_cell_types = sorted(
        {
            node["cell_type"]
            for node in graph.get("nodes", [])
            if node["cell_type"] not in schema["cell_types"]
        }
    )
    if unknown_cell_types:
        raise ValueError(
            "Raw graph contains cell types not present in the saved model schema: "
            + ", ".join(unknown_cell_types)
        )
    return vectorize_graph(graph, schema)


def _graph_schema_from_bundle(bundle: dict[str, Any]) -> dict[str, list[str]]:
    node_feature_names = list(bundle.get("node_feature_names") or [])
    edge_feature_names = list(bundle.get("edge_feature_names") or [])
    cell_types = [
        name.removeprefix("cell_type=")
        for name in node_feature_names
        if name.startswith("cell_type=")
    ]
    if not node_feature_names or not edge_feature_names:
        raise ValueError("Saved model bundle does not include graph feature schema names.")
    return {
        "cell_types": cell_types,
        "node_feature_names": node_feature_names,
        "edge_feature_names": edge_feature_names,
    }


def _validate_graph_bundle_compatibility(
    bundle: dict[str, Any],
    graph: dict[str, Any],
) -> None:
    node_feature_count = len(graph.get("node_features", [[]])[0])
    edge_feature_count = _edge_feature_count(graph)
    if node_feature_count != int(bundle["node_feature_count"]):
        raise ValueError(
            "Graph node feature width does not match the saved model bundle: "
            f"{node_feature_count} != {bundle['node_feature_count']}."
        )
    if edge_feature_count != int(bundle["edge_feature_count"]):
        raise ValueError(
            "Graph edge feature width does not match the saved model bundle: "
            f"{edge_feature_count} != {bundle['edge_feature_count']}."
        )

    graph_node_names = graph.get("node_feature_names")
    bundle_node_names = bundle.get("node_feature_names")
    if graph_node_names and bundle_node_names and graph_node_names != bundle_node_names:
        raise ValueError("Graph node feature schema does not match the saved model bundle.")

    graph_edge_names = graph.get("edge_feature_names")
    bundle_edge_names = bundle.get("edge_feature_names")
    if graph_edge_names and bundle_edge_names and graph_edge_names != bundle_edge_names:
        raise ValueError("Graph edge feature schema does not match the saved model bundle.")


def _validate_regression_target(regression_target: str) -> None:
    if regression_target not in REGRESSION_TARGETS:
        expected = "', '".join(REGRESSION_TARGETS)
        raise ValueError(f"regression_target must be one of: '{expected}'.")


def _validate_model_variant(model_variant: str) -> None:
    if model_variant not in MODEL_VARIANTS:
        raise ValueError(f"Unsupported model variant: {model_variant}")


def train_and_evaluate_gnn_ablation(
    sample_manifest_path: str | Path,
    *,
    variants: list[str] | None = None,
    hidden_dim: int = 32,
    message_passing_steps: int = 2,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    critical_path_loss_weight: float = 0.1,
    regression_target: str = "wns",
    patience: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    selected_variants = variants or list(MODEL_VARIANTS)
    for variant in selected_variants:
        _validate_model_variant(variant)
    return {
        "variants": {
            variant: train_and_evaluate_gnn(
                sample_manifest_path,
                hidden_dim=hidden_dim,
                message_passing_steps=message_passing_steps,
                epochs=epochs,
                learning_rate=learning_rate,
                critical_path_loss_weight=critical_path_loss_weight,
                regression_target=regression_target,
                model_variant=variant,
                patience=patience,
                seed=seed,
            )
            for variant in selected_variants
        }
    }


def train_and_evaluate_gnn_multiseed_ablation(
    sample_manifest_path: str | Path,
    *,
    variants: list[str] | None = None,
    seeds: list[int] | None = None,
    hidden_dim: int = 32,
    message_passing_steps: int = 2,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    critical_path_loss_weight: float = 0.1,
    regression_target: str = "wns",
    patience: int | None = None,
) -> dict[str, Any]:
    selected_variants = list(MODEL_VARIANTS) if variants is None else variants
    selected_seeds = [0, 1, 2] if seeds is None else seeds
    if not selected_seeds:
        raise ValueError("Need at least one seed.")
    for variant in selected_variants:
        _validate_model_variant(variant)

    variant_results = {}
    for variant in selected_variants:
        runs = {
            str(seed): train_and_evaluate_gnn(
                sample_manifest_path,
                hidden_dim=hidden_dim,
                message_passing_steps=message_passing_steps,
                epochs=epochs,
                learning_rate=learning_rate,
                critical_path_loss_weight=critical_path_loss_weight,
                regression_target=regression_target,
                model_variant=variant,
                patience=patience,
                seed=seed,
            )
            for seed in selected_seeds
        }
        variant_results[variant] = {
            "runs": runs,
            "summary": _summarize_seeded_gnn_runs(runs.values()),
        }

    return {
        "seeds": selected_seeds,
        "variants": variant_results,
    }


def _summarize_seeded_gnn_runs(runs: Any) -> dict[str, Any]:
    run_list = list(runs)
    split_names = sorted(
        {split for run in run_list for split in run.get("splits", {})}
    )
    return {
        "splits": {
            split: {
                "rows": _consistent_rows(
                    run["splits"][split]["rows"]
                    for run in run_list
                    if split in run["splits"]
                ),
                "mae": _metric_mean_std(
                    run["splits"][split]["mae"]
                    for run in run_list
                    if split in run["splits"]
                ),
                "rmse": _metric_mean_std(
                    run["splits"][split].get("rmse")
                    for run in run_list
                    if split in run["splits"]
                ),
                "r2": _metric_mean_std(
                    run["splits"][split].get("r2")
                    for run in run_list
                    if split in run["splits"]
                ),
                "accuracy": _metric_mean_std(
                    run["splits"][split]["accuracy"]
                    for run in run_list
                    if split in run["splits"]
                ),
                "critical_path_f1": _metric_mean_std(
                    run["splits"][split]["critical_path_f1"]
                    for run in run_list
                    if split in run["splits"]
                ),
            }
            for split in split_names
        }
    }


def _consistent_rows(values: Any) -> int | list[int] | None:
    rows = sorted({int(value) for value in values})
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0]
    return rows


def _metric_mean_std(values: Any) -> dict[str, float | None]:
    numeric_values = [float(value) for value in values if value is not None]
    if not numeric_values:
        return {"mean": None, "std": None}
    return {
        "mean": mean(numeric_values),
        "std": stdev(numeric_values) if len(numeric_values) > 1 else 0.0,
    }
