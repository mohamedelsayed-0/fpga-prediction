from __future__ import annotations

import json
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
]


def load_feature_frame(path: str | Path) -> pd.DataFrame:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    flattened = []
    for row in rows:
        flattened.append(
            {
                "design_id": row["design_id"],
                "family": row.get("metadata", {}).get("design", {}).get("family"),
                "target_clock_mhz": row["target_clock_mhz"],
                "lut_count": row["utilization"]["lut_count"] or 0,
                "ff_count": row["utilization"]["ff_count"] or 0,
                "bram_count": row["utilization"]["bram_count"] or 0,
                "wns_ns": row["timing"]["wns_ns"],
                "timing_met": row["timing"]["timing_met"],
            }
        )

    frame = pd.DataFrame(flattened)
    return frame.dropna(subset=["wns_ns", "timing_met"])


def load_graph_feature_frame(path: str | Path) -> pd.DataFrame:
    rows = []
    for graph_path in Path(path).glob("*.json"):
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
        nodes = graph["nodes"]
        node_count = len(nodes)
        rows.append(
            {
                "design_id": graph["design_id"],
                "node_count": node_count,
                "edge_count": len(graph["edges"]),
                "mean_fanin": (
                    sum(node["fanin"] for node in nodes) / node_count if node_count else 0.0
                ),
                "mean_fanout": (
                    sum(node["fanout"] for node in nodes) / node_count if node_count else 0.0
                ),
                "lut_nodes": sum(node["cell_type"] == "SB_LUT4" for node in nodes),
                "ff_nodes": sum(
                    node["cell_type"].startswith("SB_DFF") for node in nodes
                ),
                "carry_nodes": sum(node["cell_type"] == "SB_CARRY" for node in nodes),
            }
        )
    return pd.DataFrame(rows)


def attach_graph_features(frame: pd.DataFrame, graph_dir: str | Path) -> pd.DataFrame:
    graph_features = load_graph_feature_frame(graph_dir)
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


def train_and_evaluate(path: str | Path, *, graph_dir: str | Path | None = None) -> dict[str, Any]:
    frame = load_feature_frame(path)
    if graph_dir is None:
        return evaluate_baseline(frame)
    frame = attach_graph_features(frame, graph_dir)
    return evaluate_baseline(frame, feature_columns=FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS)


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


def _average_scores(scores: dict[str, list[float]]) -> dict[str, float | None]:
    return {name: (mean(values) if values else None) for name, values in scores.items()}


def _positive_class_probability(
    classifier: RandomForestClassifier,
    features: pd.DataFrame,
) -> Any:
    probabilities = classifier.predict_proba(features)
    classes = list(classifier.classes_)
    if 1 not in classes:
        return [0.0] * len(features)
    return probabilities[:, classes.index(1)]
