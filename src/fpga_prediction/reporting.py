from __future__ import annotations

from collections import Counter
from math import sqrt
from typing import Any


CONGESTION_PREDICTION_KEYS = (
    "predicted_routing_overflow",
    "predicted_congestion_score",
    "predicted_wire_utilization",
)


def summarize_prediction_payload(
    payload: dict[str, Any] | list[dict[str, Any]],
    *,
    top_n: int = 10,
) -> dict[str, Any]:
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    predictions = _prediction_rows(payload)
    model = payload.get("model", {}) if isinstance(payload, dict) else {}
    regression_target = _regression_target(model, predictions)

    return {
        "rows": len(predictions),
        "model": model,
        "regression_target": regression_target,
        "timing": _timing_summary(predictions),
        "regression": _regression_summary(predictions, regression_target),
        "top_timing_risks": [
            _compact_prediction(row)
            for row in sorted(predictions, key=_timing_risk_key)[:top_n]
        ],
        "top_congestion_risks": [
            _compact_prediction(row) | {"congestion_metric": metric}
            for metric, _, row in sorted(
                _congestion_rows(predictions),
                key=lambda item: item[1],
                reverse=True,
            )[:top_n]
        ],
        "top_critical_path_cells": _critical_path_cell_counts(predictions, top_n=top_n),
    }


def _prediction_rows(payload: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return list(payload)
    if "predictions" in payload:
        return list(payload["predictions"])
    if "prediction" in payload:
        return [payload["prediction"]]
    if any(key.startswith("predicted_") for key in payload):
        return [payload]
    raise ValueError("Prediction payload must contain predictions, prediction, or predicted_* fields.")


def _regression_target(
    model: dict[str, Any],
    predictions: list[dict[str, Any]],
) -> str | None:
    if model.get("regression_target") is not None:
        return str(model["regression_target"])
    for row in predictions:
        if row.get("regression_target") is not None:
            return str(row["regression_target"])
        actual = row.get("actual", {})
        if actual.get("regression_target") is not None:
            return str(actual["regression_target"])
    return None


def _timing_summary(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    predicted_fail_rows = sum(_predicted_timing_met(row) is False for row in predictions)
    predicted_pass_rows = sum(_predicted_timing_met(row) is True for row in predictions)
    low_probability_rows = sum(
        _as_float(row.get("timing_probability")) is not None
        and _as_float(row.get("timing_probability")) < 0.5
        for row in predictions
    )
    probabilities = [
        _as_float(row.get("timing_probability"))
        for row in predictions
        if _as_float(row.get("timing_probability")) is not None
    ]
    return {
        "predicted_pass_rows": predicted_pass_rows,
        "predicted_fail_rows": predicted_fail_rows,
        "low_probability_rows": low_probability_rows,
        "mean_timing_probability": (
            sum(probabilities) / len(probabilities) if probabilities else None
        ),
    }


def _regression_summary(
    predictions: list[dict[str, Any]],
    regression_target: str | None,
) -> dict[str, Any]:
    errors = []
    timing_correct = []
    for row in predictions:
        predicted = _as_float(row.get("predicted_regression_value"))
        actual = row.get("actual", {})
        actual_value = _as_float(actual.get("regression_value"))
        if predicted is not None and actual_value is not None:
            errors.append(predicted - actual_value)

        actual_timing = actual.get("timing_met")
        predicted_timing = _predicted_timing_met(row)
        if actual_timing is not None and predicted_timing is not None:
            timing_correct.append(bool(actual_timing) == predicted_timing)

    return {
        "target": regression_target,
        "rows_with_actual": len(errors),
        "mae": (sum(abs(error) for error in errors) / len(errors) if errors else None),
        "rmse": (sqrt(sum(error * error for error in errors) / len(errors)) if errors else None),
        "bias": (sum(errors) / len(errors) if errors else None),
        "timing_accuracy": (
            sum(timing_correct) / len(timing_correct) if timing_correct else None
        ),
    }


def _timing_risk_key(row: dict[str, Any]) -> tuple[float, float]:
    probability = _as_float(row.get("timing_probability"))
    if probability is None:
        probability = 1.0 if _predicted_timing_met(row) else 0.0
    slack = _as_float(row.get("predicted_wns_ns"))
    if slack is None:
        slack = 0.0
    return probability, slack


def _congestion_rows(predictions: list[dict[str, Any]]) -> list[tuple[str, float, dict[str, Any]]]:
    rows = []
    for row in predictions:
        metric = _congestion_metric(row)
        if metric is None:
            continue
        key, value = metric
        rows.append((key, value, row))
    return rows


def _congestion_metric(row: dict[str, Any]) -> tuple[str, float] | None:
    for key in CONGESTION_PREDICTION_KEYS:
        value = _as_float(row.get(key))
        if value is not None:
            return key.removeprefix("predicted_"), value
    return None


def _compact_prediction(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "sample_id",
        "design_id",
        "target_clock_mhz",
        "timing_probability",
        "predicted_timing_met",
        "predicted_wns_ns",
        "predicted_delay_ns",
        "predicted_regression_value",
        *CONGESTION_PREDICTION_KEYS,
    ]
    compact = {key: row[key] for key in keys if key in row}
    actual = row.get("actual")
    if isinstance(actual, dict):
        if "regression_value" in actual:
            compact["actual_regression_value"] = actual["regression_value"]
        if "timing_met" in actual:
            compact["actual_timing_met"] = actual["timing_met"]
    return compact


def _critical_path_cell_counts(
    predictions: list[dict[str, Any]],
    *,
    top_n: int,
) -> list[dict[str, Any]]:
    counts = Counter(
        cell
        for row in predictions
        for cell in row.get("predicted_critical_path_cells", [])
    )
    return [
        {"cell": cell, "count": count}
        for cell, count in counts.most_common(top_n)
    ]


def _predicted_timing_met(row: dict[str, Any]) -> bool | None:
    if row.get("predicted_timing_met") is not None:
        return bool(row["predicted_timing_met"])
    predicted_wns = _as_float(row.get("predicted_wns_ns"))
    if predicted_wns is not None:
        return predicted_wns >= 0.0
    return None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)
