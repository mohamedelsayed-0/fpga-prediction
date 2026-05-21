from __future__ import annotations

import json
import pickle
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from .dataset import read_jsonl

FEATURE_COLUMNS = [
    "target_clock_mhz",
    "lut_count",
    "ff_count",
    "bram_count",
]
GRAPH_FEATURE_COLUMNS = [
    "node_count",
    "edge_count",
    "mean_fanin",
    "mean_fanout",
    "lut_nodes",
    "ff_nodes",
    "carry_nodes",
    "mean_edge_distance",
    "max_edge_distance",
    "placement_span_x",
    "placement_span_y",
]
ROUTING_TARGET_COLUMNS = [
    "congestion_score",
    "routing_overflow",
    "wire_utilization",
]
BASELINE_MODEL_VERSION = 1
TIMING_BASELINE_KIND = "timing-random-forest"
DELAY_BASELINE_KIND = "delay-aware-random-forest"
ROUTING_BASELINE_KIND = "routing-pressure-random-forest"


def load_feature_frame(path: str | Path) -> pd.DataFrame:
    rows = read_jsonl(path)

    flattened = []
    for row in rows:
        flattened.append(
            {
                "sample_id": _sample_id_for_row(row),
                "design_id": row["design_id"],
                "family": row.get("metadata", {}).get("design", {}).get("family"),
                "target_clock_mhz": row["target_clock_mhz"],
                "lut_count": row["utilization"]["lut_count"],
                "ff_count": row["utilization"]["ff_count"],
                "bram_count": row["utilization"]["bram_count"],
                "wns_ns": row["timing"]["wns_ns"],
                "critical_path_delay_ns": row["timing"].get("critical_path_delay_ns"),
                "timing_met": row["timing"]["timing_met"],
                "congestion_score": row.get("routing", {}).get("congestion_score"),
                "routing_overflow": row.get("routing", {}).get("routing_overflow"),
                "wire_utilization": row.get("routing", {}).get("wire_utilization"),
            }
        )

    frame = pd.DataFrame(flattened)
    return frame.dropna(subset=FEATURE_COLUMNS + ["wns_ns", "timing_met"])


def load_sample_feature_frame(path: str | Path) -> pd.DataFrame:
    flattened = []
    for row in read_jsonl(path):
        labels = row["labels"]
        features = row["global_features"]
        flattened.append(
            {
                "sample_id": row["sample_id"],
                "design_id": row["design_id"],
                "family": row["family"],
                "split": row["split"],
                "target_clock_mhz": row["target_clock_mhz"],
                "lut_count": features["lut_count"],
                "ff_count": features["ff_count"],
                "bram_count": features["bram_count"],
                "wns_ns": labels["wns_ns"],
                "critical_path_delay_ns": labels.get("critical_path_delay_ns"),
                "timing_met": labels["timing_met"],
                "congestion_score": labels.get("congestion_score"),
                "routing_overflow": labels.get("routing_overflow"),
                "wire_utilization": labels.get("wire_utilization"),
            }
        )

    frame = pd.DataFrame(flattened)
    return frame.dropna(
        subset=FEATURE_COLUMNS + ["wns_ns", "critical_path_delay_ns", "timing_met"]
    )


def load_graph_feature_frame(path: str | Path) -> pd.DataFrame:
    rows = []
    for graph_path in Path(path).glob("*.json"):
        rows.append(_graph_feature_row(graph_path))
    return pd.DataFrame(rows)


def attach_graph_features(frame: pd.DataFrame, graph_dir: str | Path) -> pd.DataFrame:
    graph_features = load_graph_feature_frame(graph_dir)
    if graph_features["sample_id"].notna().any():
        return frame.merge(graph_features, on=["sample_id", "design_id"], how="inner")
    return frame.merge(graph_features, on="design_id", how="inner")


def evaluate_baseline(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    n_splits: int = 3,
) -> dict[str, Any]:
    groups = frame["design_id"]
    unique_group_count = groups.nunique()
    if unique_group_count < 2:
        raise ValueError("Need at least two distinct designs for grouped evaluation.")

    split_count = min(n_splits, unique_group_count)
    splitter = GroupKFold(n_splits=split_count)

    regression_scores: dict[str, list[float]] = {
        "mae": [],
        "rmse": [],
        "r2": [],
    }
    classification_scores: dict[str, list[float]] = {
        "accuracy": [],
        "f1": [],
        "roc_auc": [],
    }

    selected_features = feature_columns or FEATURE_COLUMNS
    features = frame[selected_features]
    wns = frame["wns_ns"]
    timing_met = frame["timing_met"].astype(int)

    for train_idx, test_idx in splitter.split(features, groups=groups):
        regressor = RandomForestRegressor(n_estimators=200, random_state=0)
        classifier = RandomForestClassifier(n_estimators=200, random_state=0)

        regressor.fit(features.iloc[train_idx], wns.iloc[train_idx])
        classifier.fit(features.iloc[train_idx], timing_met.iloc[train_idx])

        wns_pred = regressor.predict(features.iloc[test_idx])
        class_pred = classifier.predict(features.iloc[test_idx])
        class_prob = _positive_class_probability(classifier, features.iloc[test_idx])

        regression_scores["mae"].append(
            float(mean_absolute_error(wns.iloc[test_idx], wns_pred))
        )
        regression_scores["rmse"].append(
            float(mean_squared_error(wns.iloc[test_idx], wns_pred) ** 0.5)
        )
        regression_scores["r2"].append(float(r2_score(wns.iloc[test_idx], wns_pred)))

        classification_scores["accuracy"].append(
            float(accuracy_score(timing_met.iloc[test_idx], class_pred))
        )
        classification_scores["f1"].append(
            float(f1_score(timing_met.iloc[test_idx], class_pred, zero_division=0))
        )
        if timing_met.iloc[test_idx].nunique() == 2:
            classification_scores["roc_auc"].append(
                float(roc_auc_score(timing_met.iloc[test_idx], class_prob))
            )

    return {
        "rows": int(len(frame)),
        "designs": int(unique_group_count),
        "features": selected_features,
        "regression": _average_scores(regression_scores),
        "classification": _average_scores(classification_scores),
    }


def evaluate_delay_aware_baseline(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    n_splits: int = 3,
) -> dict[str, Any]:
    groups = frame["design_id"]
    unique_group_count = groups.nunique()
    if unique_group_count < 2:
        raise ValueError("Need at least two distinct designs for grouped evaluation.")

    split_count = min(n_splits, unique_group_count)
    splitter = GroupKFold(n_splits=split_count)
    selected_features = feature_columns or FEATURE_COLUMNS
    features = frame[selected_features]
    delays = frame["critical_path_delay_ns"]
    timing_met = frame["timing_met"].astype(int)
    regression_scores: dict[str, list[float]] = {"mae": [], "rmse": [], "r2": []}
    classification_scores: dict[str, list[float]] = {
        "accuracy": [],
        "f1": [],
        "roc_auc": [],
    }

    for train_idx, test_idx in splitter.split(features, groups=groups):
        regressor = RandomForestRegressor(n_estimators=200, random_state=0)
        regressor.fit(features.iloc[train_idx], delays.iloc[train_idx])

        delay_pred = regressor.predict(features.iloc[test_idx])
        wns_pred = _wns_from_delay(
            frame.iloc[test_idx]["target_clock_mhz"],
            delay_pred,
        )
        class_pred = wns_pred >= 0
        class_prob = _timing_probability_from_delay(
            frame.iloc[test_idx]["target_clock_mhz"],
            delay_pred,
        )

        regression_scores["mae"].append(
            float(mean_absolute_error(frame.iloc[test_idx]["wns_ns"], wns_pred))
        )
        regression_scores["rmse"].append(
            float(mean_squared_error(frame.iloc[test_idx]["wns_ns"], wns_pred) ** 0.5)
        )
        regression_scores["r2"].append(
            float(r2_score(frame.iloc[test_idx]["wns_ns"], wns_pred))
        )
        classification_scores["accuracy"].append(
            float(accuracy_score(timing_met.iloc[test_idx], class_pred))
        )
        classification_scores["f1"].append(
            float(f1_score(timing_met.iloc[test_idx], class_pred, zero_division=0))
        )
        if timing_met.iloc[test_idx].nunique() == 2:
            classification_scores["roc_auc"].append(
                float(roc_auc_score(timing_met.iloc[test_idx], class_prob))
            )

    return {
        "rows": int(len(frame)),
        "designs": int(unique_group_count),
        "features": selected_features,
        "regression_target": "critical_path_delay_ns",
        "regression": _average_scores(regression_scores),
        "classification": _average_scores(classification_scores),
    }


def evaluate_delay_aware_split_baseline(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    train_frame = frame[frame["split"] == "train"]
    if train_frame.empty:
        raise ValueError("Need at least one training sample.")

    selected_features = feature_columns or FEATURE_COLUMNS
    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    regressor.fit(train_frame[selected_features], train_frame["critical_path_delay_ns"])

    return {
        "rows": int(len(frame)),
        "designs": int(frame["design_id"].nunique()),
        "features": selected_features,
        "regression_target": "critical_path_delay_ns",
        "splits": {
            split: _evaluate_delay_aware_split(
                regressor,
                frame[frame["split"] == split],
                feature_columns=selected_features,
            )
            for split in ("train", "val", "test")
        },
    }


def evaluate_routing_baseline(
    frame: pd.DataFrame,
    *,
    target: str = "congestion_score",
    feature_columns: list[str] | None = None,
    n_splits: int = 3,
) -> dict[str, Any]:
    if target not in ROUTING_TARGET_COLUMNS:
        raise ValueError(
            f"Unsupported routing target '{target}'. Expected one of: "
            f"{', '.join(ROUTING_TARGET_COLUMNS)}"
        )
    routed_frame = frame.dropna(subset=[target])
    groups = routed_frame["design_id"]
    unique_group_count = groups.nunique()
    if unique_group_count < 2:
        raise ValueError("Need at least two distinct designs for grouped evaluation.")

    split_count = min(n_splits, unique_group_count)
    splitter = GroupKFold(n_splits=split_count)
    selected_features = feature_columns or FEATURE_COLUMNS
    features = routed_frame[selected_features]
    labels = routed_frame[target]
    scores: dict[str, list[float]] = {"mae": [], "rmse": [], "r2": []}

    for train_idx, test_idx in splitter.split(features, groups=groups):
        regressor = RandomForestRegressor(n_estimators=200, random_state=0)
        regressor.fit(features.iloc[train_idx], labels.iloc[train_idx])
        predictions = regressor.predict(features.iloc[test_idx])
        scores["mae"].append(
            float(mean_absolute_error(labels.iloc[test_idx], predictions))
        )
        scores["rmse"].append(
            float(mean_squared_error(labels.iloc[test_idx], predictions) ** 0.5)
        )
        scores["r2"].append(float(r2_score(labels.iloc[test_idx], predictions)))

    return {
        "rows": int(len(routed_frame)),
        "designs": int(unique_group_count),
        "features": selected_features,
        "regression_target": target,
        "regression": _average_scores(scores),
    }


def evaluate_routing_split_baseline(
    frame: pd.DataFrame,
    *,
    target: str = "congestion_score",
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    if target not in ROUTING_TARGET_COLUMNS:
        raise ValueError(
            f"Unsupported routing target '{target}'. Expected one of: "
            f"{', '.join(ROUTING_TARGET_COLUMNS)}"
        )
    routed_frame = frame.dropna(subset=[target])
    train_frame = routed_frame[routed_frame["split"] == "train"]
    if train_frame.empty:
        raise ValueError("Need at least one training sample.")

    selected_features = feature_columns or FEATURE_COLUMNS
    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    regressor.fit(train_frame[selected_features], train_frame[target])

    return {
        "rows": int(len(routed_frame)),
        "designs": int(routed_frame["design_id"].nunique()),
        "features": selected_features,
        "regression_target": target,
        "splits": {
            split: _evaluate_regression_split(
                regressor,
                routed_frame[routed_frame["split"] == split],
                feature_columns=selected_features,
                target=target,
            )
            for split in ("train", "val", "test")
        },
    }


def train_and_evaluate(path: str | Path, *, graph_dir: str | Path | None = None) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if graph_dir is None:
        return evaluate_baseline(frame)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_baseline(frame, feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS)


def train_timing_baseline_model(
    path: str | Path,
    *,
    graph_dir: str | Path | None = None,
    model_output_path: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if frame.empty:
        raise ValueError("Need at least one row with timing labels.")

    selected_features = FEATURE_COLUMNS
    if graph_dir is not None:
        frame = attach_graph_features(frame, graph_dir)
        selected_features = FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS
    if frame.empty:
        raise ValueError("No rows remained after attaching graph features.")

    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    classifier = RandomForestClassifier(n_estimators=200, random_state=0)
    labels = frame["timing_met"].astype(int)
    regressor.fit(frame[selected_features], frame["wns_ns"])
    classifier.fit(frame[selected_features], labels)

    bundle = {
        "kind": TIMING_BASELINE_KIND,
        "version": BASELINE_MODEL_VERSION,
        "feature_columns": selected_features,
        "regressor": regressor,
        "classifier": classifier,
    }
    if model_output_path is not None:
        _write_baseline_model_bundle(model_output_path, bundle)

    wns_pred = regressor.predict(frame[selected_features])
    class_pred = classifier.predict(frame[selected_features])
    class_prob = _positive_class_probability(classifier, frame[selected_features])
    return {
        "rows": int(len(frame)),
        "designs": int(frame["design_id"].nunique()),
        "features": selected_features,
        "regression_target": "wns_ns",
        "model_output": str(model_output_path) if model_output_path is not None else None,
        "training": {
            "wns_mae": float(mean_absolute_error(frame["wns_ns"], wns_pred)),
            "accuracy": float(accuracy_score(labels, class_pred)),
            "f1": float(f1_score(labels, class_pred, zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(labels, class_prob)) if labels.nunique() == 2 else None
            ),
        },
    }


def predict_timing_baseline(
    model_path: str | Path,
    *,
    target_clock_mhz: float,
    lut_count: float,
    ff_count: float,
    bram_count: float = 0.0,
    graph_path: str | Path | None = None,
) -> dict[str, Any]:
    bundle = _read_baseline_model_bundle(model_path)
    if bundle.get("kind") != TIMING_BASELINE_KIND:
        raise ValueError(
            f"Expected {TIMING_BASELINE_KIND} model, got {bundle.get('kind')!r}."
        )

    feature_frame = _prediction_feature_frame(
        bundle["feature_columns"],
        target_clock_mhz=target_clock_mhz,
        lut_count=lut_count,
        ff_count=ff_count,
        bram_count=bram_count,
        graph_path=graph_path,
    )
    wns_ns = float(bundle["regressor"].predict(feature_frame)[0])
    class_prob = _positive_class_probability(bundle["classifier"], feature_frame)
    timing_probability = float(class_prob[0])
    timing_met = bool(bundle["classifier"].predict(feature_frame)[0])
    return {
        "model_kind": bundle["kind"],
        "features": bundle["feature_columns"],
        "target_clock_mhz": float(target_clock_mhz),
        "predicted_wns_ns": wns_ns,
        "timing_probability": timing_probability,
        "predicted_timing_met": timing_met,
    }


def train_and_evaluate_delay_aware(
    path: str | Path,
    *,
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path).dropna(subset=["critical_path_delay_ns"])
    if graph_dir is None:
        return evaluate_delay_aware_baseline(frame)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_delay_aware_baseline(
        frame,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def train_delay_baseline_model(
    path: str | Path,
    *,
    graph_dir: str | Path | None = None,
    model_output_path: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path).dropna(subset=["critical_path_delay_ns"])
    if frame.empty:
        raise ValueError("Need at least one row with critical_path_delay_ns.")

    selected_features = FEATURE_COLUMNS
    if graph_dir is not None:
        frame = attach_graph_features(frame, graph_dir)
        selected_features = FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS
    if frame.empty:
        raise ValueError("No rows remained after attaching graph features.")

    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    regressor.fit(frame[selected_features], frame["critical_path_delay_ns"])

    bundle = {
        "kind": DELAY_BASELINE_KIND,
        "version": BASELINE_MODEL_VERSION,
        "feature_columns": selected_features,
        "regressor": regressor,
    }
    if model_output_path is not None:
        _write_baseline_model_bundle(model_output_path, bundle)

    delay_pred = regressor.predict(frame[selected_features])
    wns_pred = _wns_from_delay(frame["target_clock_mhz"], delay_pred)
    labels = frame["timing_met"].astype(int)
    class_pred = wns_pred >= 0
    return {
        "rows": int(len(frame)),
        "designs": int(frame["design_id"].nunique()),
        "features": selected_features,
        "regression_target": "critical_path_delay_ns",
        "model_output": str(model_output_path) if model_output_path is not None else None,
        "training": {
            "delay_mae": float(
                mean_absolute_error(frame["critical_path_delay_ns"], delay_pred)
            ),
            "wns_mae": float(mean_absolute_error(frame["wns_ns"], wns_pred)),
            "accuracy": float(accuracy_score(labels, class_pred)),
            "f1": float(f1_score(labels, class_pred, zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(labels, wns_pred)) if labels.nunique() == 2 else None
            ),
        },
    }


def predict_delay_baseline(
    model_path: str | Path,
    *,
    target_clock_mhz: float,
    lut_count: float,
    ff_count: float,
    bram_count: float = 0.0,
    graph_path: str | Path | None = None,
) -> dict[str, Any]:
    bundle = _read_baseline_model_bundle(model_path)
    if bundle.get("kind") != DELAY_BASELINE_KIND:
        raise ValueError(
            f"Expected {DELAY_BASELINE_KIND} model, got {bundle.get('kind')!r}."
        )

    feature_frame = _prediction_feature_frame(
        bundle["feature_columns"],
        target_clock_mhz=target_clock_mhz,
        lut_count=lut_count,
        ff_count=ff_count,
        bram_count=bram_count,
        graph_path=graph_path,
    )
    delay_ns = float(bundle["regressor"].predict(feature_frame)[0])
    wns_ns = float((1000.0 / target_clock_mhz) - delay_ns)
    return {
        "model_kind": bundle["kind"],
        "features": bundle["feature_columns"],
        "target_clock_mhz": float(target_clock_mhz),
        "predicted_critical_path_delay_ns": delay_ns,
        "predicted_wns_ns": wns_ns,
        "predicted_timing_met": wns_ns >= 0.0,
    }


def train_and_evaluate_delay_aware_split_manifest(
    sample_manifest_path: str | Path,
    *,
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_sample_feature_frame(sample_manifest_path)
    if graph_dir is None:
        return evaluate_delay_aware_split_baseline(frame)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_delay_aware_split_baseline(
        frame,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def train_and_evaluate_routing_pressure(
    path: str | Path,
    *,
    graph_dir: str | Path | None = None,
    target: str = "congestion_score",
) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if graph_dir is None:
        return evaluate_routing_baseline(frame, target=target)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_routing_baseline(
        frame,
        target=target,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def train_routing_baseline_model(
    path: str | Path,
    *,
    graph_dir: str | Path | None = None,
    target: str = "congestion_score",
    model_output_path: str | Path | None = None,
) -> dict[str, Any]:
    if target not in ROUTING_TARGET_COLUMNS:
        raise ValueError(
            f"Unsupported routing target '{target}'. Expected one of: "
            f"{', '.join(ROUTING_TARGET_COLUMNS)}"
        )

    frame = load_feature_frame(path)
    selected_features = FEATURE_COLUMNS
    if graph_dir is not None:
        frame = attach_graph_features(frame, graph_dir)
        selected_features = FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS

    routed_frame = frame.dropna(subset=[target])
    if routed_frame.empty:
        raise ValueError(f"Need at least one row with routing target '{target}'.")

    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    regressor.fit(routed_frame[selected_features], routed_frame[target])

    bundle = {
        "kind": ROUTING_BASELINE_KIND,
        "version": BASELINE_MODEL_VERSION,
        "target": target,
        "feature_columns": selected_features,
        "regressor": regressor,
    }
    if model_output_path is not None:
        _write_baseline_model_bundle(model_output_path, bundle)

    predictions = regressor.predict(routed_frame[selected_features])
    return {
        "rows": int(len(routed_frame)),
        "designs": int(routed_frame["design_id"].nunique()),
        "features": selected_features,
        "regression_target": target,
        "model_output": str(model_output_path) if model_output_path is not None else None,
        "training": {
            "mae": float(mean_absolute_error(routed_frame[target], predictions)),
            "rmse": float(mean_squared_error(routed_frame[target], predictions) ** 0.5),
            "r2": (
                float(r2_score(routed_frame[target], predictions))
                if len(routed_frame) >= 2
                else None
            ),
        },
    }


def predict_routing_baseline(
    model_path: str | Path,
    *,
    target_clock_mhz: float,
    lut_count: float,
    ff_count: float,
    bram_count: float = 0.0,
    graph_path: str | Path | None = None,
) -> dict[str, Any]:
    bundle = _read_baseline_model_bundle(model_path)
    if bundle.get("kind") != ROUTING_BASELINE_KIND:
        raise ValueError(
            f"Expected {ROUTING_BASELINE_KIND} model, got {bundle.get('kind')!r}."
        )

    feature_frame = _prediction_feature_frame(
        bundle["feature_columns"],
        target_clock_mhz=target_clock_mhz,
        lut_count=lut_count,
        ff_count=ff_count,
        bram_count=bram_count,
        graph_path=graph_path,
    )
    prediction = float(bundle["regressor"].predict(feature_frame)[0])
    target = bundle["target"]
    return {
        "model_kind": bundle["kind"],
        "features": bundle["feature_columns"],
        "routing_target": target,
        "target_clock_mhz": float(target_clock_mhz),
        "predicted_value": prediction,
        f"predicted_{target}": prediction,
    }


def train_and_evaluate_routing_pressure_split_manifest(
    sample_manifest_path: str | Path,
    *,
    graph_dir: str | Path | None = None,
    target: str = "congestion_score",
) -> dict[str, Any]:
    frame = load_sample_feature_frame(sample_manifest_path)
    if graph_dir is None:
        return evaluate_routing_split_baseline(frame, target=target)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_routing_split_baseline(
        frame,
        target=target,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def evaluate_cross_family(
    frame: pd.DataFrame,
    *,
    train_family: str,
    test_family: str,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    if "family" not in frame.columns:
        raise ValueError("Cross-family evaluation requires a family column.")

    train_frame = frame[frame["family"] == train_family]
    test_frame = frame[frame["family"] == test_family]
    if train_frame.empty:
        raise ValueError(f"No rows found for train family '{train_family}'.")
    if test_frame.empty:
        raise ValueError(f"No rows found for test family '{test_family}'.")

    selected_features = feature_columns or FEATURE_COLUMNS
    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    classifier = RandomForestClassifier(n_estimators=200, random_state=0)

    regressor.fit(train_frame[selected_features], train_frame["wns_ns"])
    classifier.fit(
        train_frame[selected_features],
        train_frame["timing_met"].astype(int),
    )

    wns_pred = regressor.predict(test_frame[selected_features])
    class_pred = classifier.predict(test_frame[selected_features])
    class_prob = _positive_class_probability(classifier, test_frame[selected_features])
    test_labels = test_frame["timing_met"].astype(int)

    classification = {
        "accuracy": float(accuracy_score(test_labels, class_pred)),
        "f1": float(f1_score(test_labels, class_pred, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(test_labels, class_prob))
            if test_labels.nunique() == 2
            else None
        ),
    }
    return {
        "train_family": train_family,
        "test_family": test_family,
        "train_rows": int(len(train_frame)),
        "test_rows": int(len(test_frame)),
        "train_designs": int(train_frame["design_id"].nunique()),
        "test_designs": int(test_frame["design_id"].nunique()),
        "features": selected_features,
        "regression": {
            "mae": float(mean_absolute_error(test_frame["wns_ns"], wns_pred)),
            "rmse": float(mean_squared_error(test_frame["wns_ns"], wns_pred) ** 0.5),
            "r2": float(r2_score(test_frame["wns_ns"], wns_pred)),
        },
        "classification": classification,
    }


def train_and_evaluate_cross_family(
    path: str | Path,
    *,
    train_family: str,
    test_family: str,
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if graph_dir is None:
        return evaluate_cross_family(
            frame,
            train_family=train_family,
            test_family=test_family,
        )
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_cross_family(
        frame,
        train_family=train_family,
        test_family=test_family,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def evaluate_cross_family_matrix(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    if "family" not in frame.columns:
        raise ValueError("Cross-family evaluation requires a family column.")

    families = sorted(family for family in frame["family"].dropna().unique())
    pairs = [
        evaluate_cross_family(
            frame,
            train_family=train_family,
            test_family=test_family,
            feature_columns=feature_columns,
        )
        for train_family in families
        for test_family in families
        if train_family != test_family
    ]
    return {
        "families": families,
        "pairs": pairs,
    }


def train_and_evaluate_cross_family_matrix(
    path: str | Path,
    *,
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if graph_dir is None:
        return evaluate_cross_family_matrix(frame)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_cross_family_matrix(
        frame,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def evaluate_cross_frequency(
    frame: pd.DataFrame,
    *,
    train_frequencies_mhz: list[float],
    test_frequencies_mhz: list[float],
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    train_frame = frame[frame["target_clock_mhz"].isin(train_frequencies_mhz)]
    test_frame = frame[frame["target_clock_mhz"].isin(test_frequencies_mhz)]
    if train_frame.empty:
        raise ValueError("No rows found for the requested training frequencies.")
    if test_frame.empty:
        raise ValueError("No rows found for the requested test frequencies.")

    selected_features = feature_columns or FEATURE_COLUMNS
    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    classifier = RandomForestClassifier(n_estimators=200, random_state=0)

    regressor.fit(train_frame[selected_features], train_frame["wns_ns"])
    classifier.fit(
        train_frame[selected_features],
        train_frame["timing_met"].astype(int),
    )

    wns_pred = regressor.predict(test_frame[selected_features])
    class_pred = classifier.predict(test_frame[selected_features])
    class_prob = _positive_class_probability(classifier, test_frame[selected_features])
    test_labels = test_frame["timing_met"].astype(int)

    return {
        "train_frequencies_mhz": sorted(float(freq) for freq in train_frequencies_mhz),
        "test_frequencies_mhz": sorted(float(freq) for freq in test_frequencies_mhz),
        "train_rows": int(len(train_frame)),
        "test_rows": int(len(test_frame)),
        "train_designs": int(train_frame["design_id"].nunique()),
        "test_designs": int(test_frame["design_id"].nunique()),
        "features": selected_features,
        "regression": {
            "mae": float(mean_absolute_error(test_frame["wns_ns"], wns_pred)),
            "rmse": float(mean_squared_error(test_frame["wns_ns"], wns_pred) ** 0.5),
            "r2": float(r2_score(test_frame["wns_ns"], wns_pred)),
        },
        "classification": {
            "accuracy": float(accuracy_score(test_labels, class_pred)),
            "f1": float(f1_score(test_labels, class_pred, zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(test_labels, class_prob))
                if test_labels.nunique() == 2
                else None
            ),
        },
    }


def evaluate_delay_aware_cross_frequency(
    frame: pd.DataFrame,
    *,
    train_frequencies_mhz: list[float],
    test_frequencies_mhz: list[float],
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    train_frame = frame[frame["target_clock_mhz"].isin(train_frequencies_mhz)]
    test_frame = frame[frame["target_clock_mhz"].isin(test_frequencies_mhz)]
    if train_frame.empty:
        raise ValueError("No rows found for the requested training frequencies.")
    if test_frame.empty:
        raise ValueError("No rows found for the requested test frequencies.")

    selected_features = feature_columns or FEATURE_COLUMNS
    regressor = RandomForestRegressor(n_estimators=200, random_state=0)
    regressor.fit(train_frame[selected_features], train_frame["critical_path_delay_ns"])

    delay_pred = regressor.predict(test_frame[selected_features])
    wns_pred = _wns_from_delay(test_frame["target_clock_mhz"], delay_pred)
    class_pred = wns_pred >= 0
    class_prob = _timing_probability_from_delay(
        test_frame["target_clock_mhz"],
        delay_pred,
    )
    test_labels = test_frame["timing_met"].astype(int)
    return {
        "train_frequencies_mhz": sorted(float(freq) for freq in train_frequencies_mhz),
        "test_frequencies_mhz": sorted(float(freq) for freq in test_frequencies_mhz),
        "train_rows": int(len(train_frame)),
        "test_rows": int(len(test_frame)),
        "train_designs": int(train_frame["design_id"].nunique()),
        "test_designs": int(test_frame["design_id"].nunique()),
        "features": selected_features,
        "regression_target": "critical_path_delay_ns",
        "regression": {
            "mae": float(mean_absolute_error(test_frame["wns_ns"], wns_pred)),
            "rmse": float(mean_squared_error(test_frame["wns_ns"], wns_pred) ** 0.5),
            "r2": float(r2_score(test_frame["wns_ns"], wns_pred)),
        },
        "classification": {
            "accuracy": float(accuracy_score(test_labels, class_pred)),
            "f1": float(f1_score(test_labels, class_pred, zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(test_labels, class_prob))
                if test_labels.nunique() == 2
                else None
            ),
        },
    }


def train_and_evaluate_cross_frequency(
    path: str | Path,
    *,
    train_frequencies_mhz: list[float],
    test_frequencies_mhz: list[float],
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if graph_dir is None:
        return evaluate_cross_frequency(
            frame,
            train_frequencies_mhz=train_frequencies_mhz,
            test_frequencies_mhz=test_frequencies_mhz,
        )
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_cross_frequency(
        frame,
        train_frequencies_mhz=train_frequencies_mhz,
        test_frequencies_mhz=test_frequencies_mhz,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def train_and_evaluate_delay_aware_cross_frequency(
    path: str | Path,
    *,
    train_frequencies_mhz: list[float],
    test_frequencies_mhz: list[float],
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path).dropna(subset=["critical_path_delay_ns"])
    if graph_dir is None:
        return evaluate_delay_aware_cross_frequency(
            frame,
            train_frequencies_mhz=train_frequencies_mhz,
            test_frequencies_mhz=test_frequencies_mhz,
        )
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_delay_aware_cross_frequency(
        frame,
        train_frequencies_mhz=train_frequencies_mhz,
        test_frequencies_mhz=test_frequencies_mhz,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def evaluate_cross_frequency_matrix(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    frequencies = sorted(float(freq) for freq in frame["target_clock_mhz"].unique())
    pairs = [
        evaluate_cross_frequency(
            frame,
            train_frequencies_mhz=[train_frequency],
            test_frequencies_mhz=[test_frequency],
            feature_columns=feature_columns,
        )
        for train_frequency in frequencies
        for test_frequency in frequencies
        if train_frequency != test_frequency
    ]
    return {
        "frequencies_mhz": frequencies,
        "pairs": pairs,
    }


def train_and_evaluate_cross_frequency_matrix(
    path: str | Path,
    *,
    graph_dir: str | Path | None = None,
) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if graph_dir is None:
        return evaluate_cross_frequency_matrix(frame)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_cross_frequency_matrix(
        frame,
        feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS,
    )


def _average_scores(scores: dict[str, list[float]]) -> dict[str, float | None]:
    return {name: (mean(values) if values else None) for name, values in scores.items()}


def _graph_feature_row(graph_path: str | Path) -> dict[str, Any]:
    path = Path(graph_path)
    graph = json.loads(path.read_text(encoding="utf-8"))
    nodes = graph["nodes"]
    edges = graph["edges"]
    node_count = len(nodes)
    x_coords = [node.get("bel_x", 0) for node in nodes]
    y_coords = [node.get("bel_y", 0) for node in nodes]
    edge_distances = [edge.get("manhattan_distance", 0) for edge in edges]
    return {
        "sample_id": path.stem if "@" in path.stem else None,
        "design_id": graph["design_id"],
        "node_count": node_count,
        "edge_count": len(edges),
        "mean_fanin": (
            sum(node["fanin"] for node in nodes) / node_count if node_count else 0.0
        ),
        "mean_fanout": (
            sum(node["fanout"] for node in nodes) / node_count if node_count else 0.0
        ),
        "lut_nodes": sum(_is_lut_node(node) for node in nodes),
        "ff_nodes": sum(_is_ff_node(node) for node in nodes),
        "carry_nodes": sum(_has_carry_node(node) for node in nodes),
        "mean_edge_distance": (
            sum(edge_distances) / len(edge_distances) if edge_distances else 0.0
        ),
        "max_edge_distance": max(edge_distances) if edge_distances else 0.0,
        "placement_span_x": max(x_coords) - min(x_coords) if x_coords else 0.0,
        "placement_span_y": max(y_coords) - min(y_coords) if y_coords else 0.0,
    }


def _write_baseline_model_bundle(path: str | Path, bundle: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(bundle, handle)


def _read_baseline_model_bundle(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        bundle = pickle.load(handle)
    if bundle.get("version") != BASELINE_MODEL_VERSION:
        raise ValueError(
            f"Unsupported baseline model version {bundle.get('version')!r}; "
            f"expected {BASELINE_MODEL_VERSION}."
        )
    return bundle


def _prediction_feature_frame(
    feature_columns: list[str],
    *,
    target_clock_mhz: float,
    lut_count: float,
    ff_count: float,
    bram_count: float,
    graph_path: str | Path | None,
) -> pd.DataFrame:
    values: dict[str, float] = {
        "target_clock_mhz": float(target_clock_mhz),
        "lut_count": float(lut_count),
        "ff_count": float(ff_count),
        "bram_count": float(bram_count),
    }
    if graph_path is not None:
        values.update(
            {
                name: float(value)
                for name, value in _graph_feature_row(graph_path).items()
                if name in GRAPH_FEATURE_COLUMNS
            }
        )

    missing = [name for name in feature_columns if name not in values]
    if missing:
        raise ValueError(
            "Model requires graph features; pass --graph with a raw graph JSON file. "
            f"Missing: {', '.join(missing)}"
        )
    return pd.DataFrame([{name: values[name] for name in feature_columns}])


def _evaluate_delay_aware_split(
    regressor: RandomForestRegressor,
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
) -> dict[str, Any]:
    if frame.empty:
        return {"rows": 0, "mae": None, "accuracy": None, "f1": None, "roc_auc": None}

    delay_pred = regressor.predict(frame[feature_columns])
    wns_pred = _wns_from_delay(frame["target_clock_mhz"], delay_pred)
    class_pred = wns_pred >= 0
    class_prob = _timing_probability_from_delay(frame["target_clock_mhz"], delay_pred)
    labels = frame["timing_met"].astype(int)
    return {
        "rows": int(len(frame)),
        "mae": float(mean_absolute_error(frame["wns_ns"], wns_pred)),
        "accuracy": float(accuracy_score(labels, class_pred)),
        "f1": float(f1_score(labels, class_pred, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(labels, class_prob)) if labels.nunique() == 2 else None
        ),
    }


def _evaluate_regression_split(
    regressor: RandomForestRegressor,
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    target: str,
) -> dict[str, Any]:
    if frame.empty:
        return {"rows": 0, "mae": None, "rmse": None, "r2": None}

    predictions = regressor.predict(frame[feature_columns])
    return {
        "rows": int(len(frame)),
        "mae": float(mean_absolute_error(frame[target], predictions)),
        "rmse": float(mean_squared_error(frame[target], predictions) ** 0.5),
        "r2": float(r2_score(frame[target], predictions))
        if len(frame) >= 2
        else None,
    }


def _positive_class_probability(
    classifier: RandomForestClassifier,
    features: pd.DataFrame,
) -> Any:
    probabilities = classifier.predict_proba(features)
    classes = list(classifier.classes_)
    if 1 not in classes:
        return [0.0] * len(features)
    return probabilities[:, classes.index(1)]


def _wns_from_delay(target_clock_mhz: pd.Series, delay_pred: Any) -> Any:
    return (1000.0 / target_clock_mhz.to_numpy()) - delay_pred


def _timing_probability_from_delay(target_clock_mhz: pd.Series, delay_pred: Any) -> Any:
    # Monotonic score for ROC-AUC: larger margin implies higher pass likelihood.
    return _wns_from_delay(target_clock_mhz, delay_pred)


def _sample_id_for_row(row: dict[str, Any]) -> str:
    suffix = str(row["target_clock_mhz"]).replace(".", "p")
    sample_id = f"{row['design_id']}@{suffix}mhz"
    route_seed = row.get("metadata", {}).get("route_seed")
    if route_seed is not None:
        sample_id += f"@seed{route_seed}"
    return sample_id


def _is_lut_node(node: dict[str, Any]) -> bool:
    return node["cell_type"] in {"SB_LUT4", "ICESTORM_LC"}


def _is_ff_node(node: dict[str, Any]) -> bool:
    return node["cell_type"].startswith("SB_DFF") or bool(node.get("is_ff"))


def _has_carry_node(node: dict[str, Any]) -> bool:
    return node["cell_type"] == "SB_CARRY" or bool(node.get("has_carry"))
