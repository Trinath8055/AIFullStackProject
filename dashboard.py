"""Server-rendered HTML error-analysis dashboard for Day 5.

Jinja2 is intentionally not used. Every dynamic value passes through
``html.escape`` before it reaches the page, including ticket text and reviewer
notes, so logged feedback cannot inject markup or script.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from html import escape
from typing import Any

PROJECT_NAME = "VJ Assist AI"
DASHBOARD_TITLE = "Error Analysis Dashboard"


def _h(value: object) -> str:
    """Escape a value for safe insertion into HTML text or attributes."""
    return escape("" if value is None else str(value), quote=True)


def _finite_float(value: object) -> float | None:
    """Return a finite numeric value, or None for missing/invalid input."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_accuracy(value: object) -> str:
    """Format an accuracy or return N/A when it is unavailable."""
    number = _finite_float(value)
    if number is None:
        return "N/A"
    return f"{number:.2%}"


def _format_confidence(value: object) -> str:
    """Format a confidence score, or N/A when it is unavailable."""
    number = _finite_float(value)
    if number is None:
        return "N/A"
    return f"{number:.2%}"


def _shorten(value: object, length: int = 180) -> str:
    """Shorten long ticket text or notes before escaping."""
    text = "" if value is None else str(value)
    if len(text) <= length:
        return text
    return text[: length - 1].rstrip() + "…"


def _result_badge(correct: object) -> str:
    """Return a small correct/incorrect badge."""
    if bool(correct):
        return '<span class="badge badge-correct">Correct</span>'
    return '<span class="badge badge-incorrect">Incorrect</span>'


def _render_summary_cards(summary: Mapping[str, Any] | None) -> str:
    """Render the headline metric cards."""
    if summary is None:
        return ""

    total = summary.get("total_validation_samples", 0)
    correct = summary.get("correct_predictions", 0)
    incorrect = summary.get("incorrect_predictions", 0)
    low = summary.get("low_confidence_count", 0)
    threshold = summary.get("review_threshold")

    cards = [
        ("Validation samples", _h(total), "Held-out rows evaluated"),
        ("Overall accuracy", _h(_format_accuracy(summary.get("overall_accuracy"))), "Correct / total"),
        ("Correct predictions", _h(correct), "Matched the expected label"),
        ("Incorrect predictions", _h(incorrect), "Actual / predicted mismatch"),
        ("Low-confidence cases", _h(low), "Flagged for manual review"),
        ("Review threshold", _h(_format_confidence(threshold)), "Shared by API and analysis"),
    ]
    rendered = "".join(
        f'<article class="card"><p class="card-label">{label}</p>'
        f'<p class="card-value">{value}</p>'
        f'<p class="card-note">{note}</p></article>'
        for label, value, note in cards
    )
    return f'<section class="cards" aria-label="Summary metrics">{rendered}</section>'


def _render_class_table(summary: Mapping[str, Any] | None) -> str:
    """Render class-wise accuracy, including classes with no samples."""
    if summary is None:
        return ""

    class_metrics = summary.get("class_wise_accuracy") or {}
    if not class_metrics:
        return (
            '<div class="empty">No class-wise results are available.</div>'
        )

    rows: list[str] = []
    for label, metric in class_metrics.items():
        data = metric if isinstance(metric, Mapping) else {}
        total = data.get("total", 0)
        correct = data.get("correct", 0)
        accuracy = _finite_float(data.get("accuracy"))
        if accuracy is None:
            accuracy_cell = (
                '<span class="muted">N/A '
                f'<span class="small">({_h(total)} samples)</span></span>'
            )
            row_class = " class=\"zero-support\""
        else:
            accuracy_cell = _h(_format_accuracy(accuracy))
            row_class = ""
        rows.append(
            f"<tr{row_class}><td>{_h(label)}</td>"
            f"<td class=\"num\">{_h(total)}</td>"
            f"<td class=\"num\">{_h(correct)}</td>"
            f"<td class=\"num\">{accuracy_cell}</td></tr>"
        )

    return f"""
    <div class="table-wrap">
      <table>
        <caption>Accuracy for each target category in the held-out split.</caption>
        <thead><tr><th scope="col">Category</th><th scope="col" class="num">Samples</th><th scope="col" class="num">Correct</th><th scope="col" class="num">Accuracy</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    """


def _render_misclassification_table(summary: Mapping[str, Any] | None) -> str:
    """Render the most common actual-to-predicted mistakes."""
    if summary is None:
        return ""

    pairs = summary.get("common_misclassification_pairs") or []
    if not pairs:
        return '<div class="empty">No misclassifications in the validation split.</div>'

    rows = "".join(
        f"<tr><td>{_h(pair.get('actual'))}</td>"
        f"<td class=\"arrow\">→</td>"
        f"<td>{_h(pair.get('predicted'))}</td>"
        f"<td class=\"num\">{_h(pair.get('count'))}</td></tr>"
        for pair in pairs
        if isinstance(pair, Mapping)
    )
    return f"""
    <div class="table-wrap">
      <table>
        <caption>Actual label vs. predicted label, ordered by frequency.</caption>
        <thead><tr><th scope="col">Actual</th><th scope="col"></th><th scope="col">Predicted</th><th scope="col" class="num">Count</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """


def _render_low_confidence_table(summary: Mapping[str, Any] | None) -> str:
    """Render low-confidence examples with clear correct/incorrect badges."""
    if summary is None:
        return ""

    examples = summary.get("low_confidence_examples") or []
    if not examples:
        return '<div class="empty">No low-confidence validation examples.</div>'

    rows = "".join(
        f"<tr><td class=\"ticket\">{_h(_shorten(example.get('text')))}</td>"
        f"<td>{_h(example.get('actual_label'))}</td>"
        f"<td>{_h(example.get('predicted_label'))}</td>"
        f"<td class=\"num\">{_h(_format_confidence(example.get('confidence')))}</td>"
        f"<td>{_result_badge(example.get('correct'))}</td></tr>"
        for example in examples
        if isinstance(example, Mapping)
    )
    return f"""
    <div class="table-wrap">
      <table>
        <caption>Most uncertain held-out examples, lowest confidence first.</caption>
        <thead><tr><th scope="col">Ticket text</th><th scope="col">Actual</th><th scope="col">Predicted</th><th scope="col" class="num">Confidence</th><th scope="col">Result</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """


def _render_feedback_table(
    feedback: Sequence[Mapping[str, Any]],
    feedback_error: str | None,
) -> str:
    """Render recent reviewer feedback, newest first."""
    if feedback_error:
        return (
            '<div class="alert alert-warning">'
            f"Feedback could not be displayed: {_h(feedback_error)}"
            "</div>"
        )
    if not feedback:
        return (
            '<div class="empty">No reviewer feedback has been logged yet. '
            "Use <code>POST /feedback</code> to add the first record.</div>"
        )

    rows = "".join(
        f"<tr><td class=\"nowrap\">{_h(record.get('timestamp'))}</td>"
        f"<td class=\"ticket\">{_h(_shorten(record.get('ticket_text')))}</td>"
        f"<td>{_h(record.get('predicted_label'))}</td>"
        f"<td>{_h(record.get('corrected_label') or '—')}</td>"
        f"<td class=\"num\">{_h(_format_confidence(record.get('confidence')))}</td>"
        f"<td class=\"notes\">{_h(_shorten(record.get('reviewer_notes') or '—'))}</td></tr>"
        for record in feedback
        if isinstance(record, Mapping)
    )
    return f"""
    <div class="table-wrap">
      <table>
        <caption>Newest records first. This view is for local reviewers only.</caption>
        <thead><tr><th scope="col">Timestamp (UTC)</th><th scope="col">Ticket text</th><th scope="col">Predicted</th><th scope="col">Corrected</th><th scope="col" class="num">Confidence</th><th scope="col">Reviewer notes</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """


def render_dashboard(
    summary: Mapping[str, Any] | None,
    feedback: Sequence[Mapping[str, Any]],
    analysis_error: str | None = None,
    feedback_error: str | None = None,
) -> str:
    """Return a complete, escaped HTML dashboard page."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if analysis_error:
        analysis_section = (
            '<div class="alert alert-error">'
            "<strong>Validation results are unavailable.</strong> "
            f"{_h(analysis_error)}"
            "</div>"
        )
        cards = ""
        class_table = ""
        pair_table = ""
        low_table = ""
    elif summary is None:
        analysis_section = (
            '<div class="alert alert-error">'
            "<strong>Validation results are unavailable.</strong> "
            "Run the preprocessing and training scripts, then refresh this page."
            "</div>"
        )
        cards = ""
        class_table = ""
        pair_table = ""
        low_table = ""
    else:
        source = summary.get("validation_source")
        model = summary.get("model")
        analysis_section = (
            '<div class="meta">'
            f"<span><strong>Model:</strong> {_h(model)}</span>"
            f"<span><strong>Validation source:</strong> {_h(source)}</span>"
            "</div>"
        )
        cards = _render_summary_cards(summary)
        class_table = _render_class_table(summary)
        pair_table = _render_misclassification_table(summary)
        low_table = _render_low_confidence_table(summary)

    feedback_table = _render_feedback_table(feedback, feedback_error)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_h(PROJECT_NAME)} – {_h(DASHBOARD_TITLE)}</title>
  <style>
    :root {{
      --ink: #132238;
      --muted: #5d6b7c;
      --line: #d9e1ea;
      --brand: #123c69;
      --brand-soft: #e8f0f8;
      --ok-bg: #e7f6ec;
      --ok-ink: #17663a;
      --bad-bg: #fdecec;
      --bad-ink: #9b1c1c;
      --warn-bg: #fff7e6;
      --warn-ink: #8a5a00;
      --bg: #f4f7fb;
      --card: #ffffff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
      line-height: 1.5;
    }}
    .page {{ max-width: 1180px; margin: 0 auto; padding: 0 20px 48px; }}
    header {{
      background: linear-gradient(135deg, #123c69, #1f6aa5);
      color: #fff;
      margin-bottom: 28px;
      padding: 34px 0 30px;
    }}
    header .page {{ padding-bottom: 0; }}
    .eyebrow {{
      margin: 0 0 6px;
      font-size: .78rem;
      letter-spacing: .12em;
      text-transform: uppercase;
      opacity: .82;
    }}
    h1 {{ margin: 0; font-size: clamp(1.7rem, 3vw, 2.4rem); }}
    header p {{ margin: 8px 0 0; max-width: 780px; opacity: .9; }}
    h2 {{
      margin: 34px 0 12px;
      font-size: 1.25rem;
      border-left: 4px solid #1f6aa5;
      padding-left: 10px;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 14px;
      margin-top: 20px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(16, 37, 61, .05);
    }}
    .card-label {{
      margin: 0;
      color: var(--muted);
      font-size: .78rem;
      font-weight: 700;
      letter-spacing: .04em;
      text-transform: uppercase;
    }}
    .card-value {{ margin: 6px 0 2px; font-size: 1.7rem; font-weight: 700; }}
    .card-note {{ margin: 0; color: var(--muted); font-size: .82rem; }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px 22px;
      margin: 14px 0 0;
      color: var(--muted);
      font-size: .9rem;
    }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      box-shadow: 0 1px 2px rgba(16, 37, 61, .05);
    }}
    table {{ width: 100%; border-collapse: collapse; min-width: 640px; }}
    caption {{
      caption-side: top;
      text-align: left;
      padding: 12px 16px 8px;
      color: var(--muted);
      font-size: .86rem;
    }}
    th, td {{
      padding: 10px 16px;
      border-top: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: var(--brand-soft);
      color: var(--brand);
      font-size: .78rem;
      letter-spacing: .04em;
      text-transform: uppercase;
    }}
    tbody tr:hover {{ background: #f9fbfd; }}
    .num {{ text-align: right; white-space: nowrap; }}
    .arrow {{ color: var(--muted); text-align: center; width: 36px; }}
    .ticket {{ min-width: 260px; max-width: 420px; word-break: break-word; }}
    .notes {{ min-width: 180px; max-width: 300px; white-space: pre-wrap; word-break: break-word; }}
    .nowrap {{ white-space: nowrap; font-variant-numeric: tabular-nums; }}
    .muted, .small {{ color: var(--muted); }}
    .small {{ font-size: .8rem; }}
    .zero-support td {{ color: var(--muted); }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: .75rem;
      font-weight: 700;
      white-space: nowrap;
    }}
    .badge-correct {{ background: var(--ok-bg); color: var(--ok-ink); }}
    .badge-incorrect {{ background: var(--bad-bg); color: var(--bad-ink); }}
    .empty, .alert {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 16px;
    }}
    .empty {{ color: var(--muted); }}
    .alert-error {{ background: var(--bad-bg); border-color: #f2c7c7; color: var(--bad-ink); }}
    .alert-warning {{ background: var(--warn-bg); border-color: #f0d9a8; color: var(--warn-ink); }}
    code {{
      background: #eef3f8;
      border: 1px solid #dce5ee;
      border-radius: 4px;
      padding: 1px 5px;
      font-size: .86em;
    }}
    footer {{
      margin-top: 38px;
      padding-top: 16px;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: .82rem;
    }}
    @media (max-width: 640px) {{
      .page {{ padding-left: 14px; padding-right: 14px; }}
      th, td {{ padding: 9px 10px; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="page">
      <p class="eyebrow">Day 5 · Explainable inference</p>
      <h1>{_h(PROJECT_NAME)}</h1>
      <p>{_h(DASHBOARD_TITLE)} — validation quality, common mistakes, low-confidence cases, and recent reviewer feedback.</p>
    </div>
  </header>

  <main class="page">
    {analysis_section}
    {cards}

    <h2>Class-wise performance</h2>
    {class_table}

    <h2>Common misclassifications</h2>
    {pair_table}

    <h2>Low-confidence examples</h2>
    {low_table}

    <h2>Recent reviewer feedback</h2>
    {feedback_table}

    <footer>
      Generated at {_h(generated_at)}. Local reviewer view only; do not expose
      this page publicly. Ticket text and reviewer notes are HTML-escaped before
      rendering.
    </footer>
  </main>
</body>
</html>
"""
