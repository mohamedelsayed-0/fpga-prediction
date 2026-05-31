from __future__ import annotations

from collections import Counter
from html import escape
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


def render_prediction_report_html(summary: dict[str, Any]) -> str:
    title = "FPGA Prediction Risk Report"
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{title}</title>",
            "<style>",
            _REPORT_CSS,
            "</style>",
            "</head>",
            "<body>",
            '<main class="shell">',
            _hero_html(summary),
            '<section class="grid">',
            _metric_card("Rows Scored", summary.get("rows")),
            _metric_card(
                "Predicted Fails",
                summary.get("timing", {}).get("predicted_fail_rows"),
            ),
            _metric_card(
                "Mean Timing Probability",
                _format_number(summary.get("timing", {}).get("mean_timing_probability")),
            ),
            _metric_card("MAE", _format_number(summary.get("regression", {}).get("mae"))),
            "</section>",
            '<section class="panel">',
            "<h2>Highest Timing Risk</h2>",
            _prediction_table(summary.get("top_timing_risks", [])),
            "</section>",
            '<section class="panel">',
            "<h2>Highest Congestion Risk</h2>",
            _prediction_table(summary.get("top_congestion_risks", [])),
            "</section>",
            '<section class="panel">',
            "<h2>Recurring Critical Path Cells</h2>",
            _cell_table(summary.get("top_critical_path_cells", [])),
            "</section>",
            "</main>",
            "</body>",
            "</html>",
        ]
    )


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


def _hero_html(summary: dict[str, Any]) -> str:
    model = summary.get("model", {})
    model_bits = [
        str(model[key])
        for key in ("model_kind", "model_variant", "regression_target")
        if model.get(key) is not None
    ]
    if not model_bits and summary.get("regression_target") is not None:
        model_bits.append(str(summary["regression_target"]))
    subtitle = " / ".join(model_bits) if model_bits else "prediction summary"
    return (
        '<section class="hero">'
        "<p>Pre-route FPGA timing and routing risk</p>"
        "<h1>FPGA Prediction Risk Report</h1>"
        f"<span>{escape(subtitle)}</span>"
        "</section>"
    )


def _metric_card(label: str, value: Any) -> str:
    return (
        '<article class="card">'
        f"<span>{escape(label)}</span>"
        f"<strong>{escape(str(value if value is not None else 'n/a'))}</strong>"
        "</article>"
    )


def _prediction_table(rows: list[dict[str, Any]]) -> str:
    columns = [
        "sample_id",
        "design_id",
        "target_clock_mhz",
        "timing_probability",
        "predicted_timing_met",
        "predicted_wns_ns",
        "predicted_regression_value",
        "predicted_congestion_score",
        "predicted_routing_overflow",
        "predicted_wire_utilization",
        "congestion_metric",
    ]
    return _table(
        columns,
        [
            {column: _format_number(row.get(column)) for column in columns}
            for row in rows
        ],
    )


def _cell_table(rows: list[dict[str, Any]]) -> str:
    return _table(["cell", "count"], rows)


def _table(columns: list[str], rows: list[dict[str, Any]]) -> str:
    if not rows:
        return '<p class="empty">No rows available.</p>'
    header = "".join(f"<th>{escape(column)}</th>" for column in columns)
    body_rows = []
    for row in rows:
        body_rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(str(row.get(column, '')))}</td>"
                for column in columns
            )
            + "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr>{header}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def _format_number(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    return value


_REPORT_CSS = """
:root {
  --ink: #171411;
  --muted: #6d655b;
  --paper: #f7f0e6;
  --panel: #fffaf2;
  --line: #ded0bf;
  --accent: #bb3e1f;
  --accent-2: #246a73;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  color: var(--ink);
  font-family: Georgia, "Times New Roman", serif;
  background:
    radial-gradient(circle at top left, rgba(187, 62, 31, 0.20), transparent 28rem),
    linear-gradient(135deg, #f8ead6, #eef3ef 48%, #f5efe4);
}
.shell { width: min(1180px, calc(100% - 32px)); margin: 0 auto; padding: 42px 0; }
.hero {
  border: 1px solid var(--line);
  background: rgba(255, 250, 242, 0.82);
  padding: 30px;
  box-shadow: 10px 10px 0 rgba(36, 106, 115, 0.14);
}
.hero p, .card span { color: var(--accent); text-transform: uppercase; letter-spacing: .12em; }
.hero h1 { margin: 8px 0; font-size: clamp(2.4rem, 7vw, 5.4rem); line-height: .9; }
.hero span { color: var(--muted); font-size: 1.05rem; }
.grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 28px 0; }
.card, .panel {
  border: 1px solid var(--line);
  background: rgba(255, 250, 242, 0.9);
}
.card { padding: 18px; }
.card strong { display: block; margin-top: 8px; font-size: 2rem; }
.panel { margin: 18px 0; padding: 22px; }
.panel h2 { margin: 0 0 14px; font-size: 1.35rem; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; min-width: 760px; }
th, td { border-bottom: 1px solid var(--line); padding: 10px 8px; text-align: left; }
th { color: var(--accent-2); font-size: .82rem; text-transform: uppercase; letter-spacing: .08em; }
td { font-variant-numeric: tabular-nums; }
.empty { color: var(--muted); }
@media (max-width: 800px) {
  .grid { grid-template-columns: repeat(2, 1fr); }
  .hero { padding: 22px; }
}
@media (max-width: 520px) {
  .grid { grid-template-columns: 1fr; }
}
"""
