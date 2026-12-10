"""Incident explainer producing structured and plain-English diagnostics (Spec Section 16)."""

from __future__ import annotations

from typing import Any

from skyguard.types import Incident

_UNITS = {
    "temperature": "degC",
    "pressure": "mbar",
    "humidity": "%",
}


def explain(incident: Incident, companion_context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return structured, human-readable explanation for an Incident."""
    unit = _UNITS.get(incident.channel, "")
    last_rev = incident.revisions[-1] if incident.revisions else None
    ev = last_rev.evidence if last_rev else {}

    comp_z = ev.get("companion_max_z")
    lstm_full = ev.get("lstm_full", ev.get("max_lstm_full"))

    if companion_context is not None:
        companion_summary = str(companion_context.get("summary", ""))
    elif incident.state == "RECLASSIFIED_WEATHER":
        companion_summary = (
            f"Companions co-moved or explained the change (companion z={comp_z}, "
            f"target LSTM residual={lstm_full})."
        )
    elif comp_z is not None:
        companion_summary = (
            f"Companions remained near normal forecast (max companion z={comp_z}) while "
            f"{incident.channel} deviated (LSTM full score={lstm_full})."
        )
    else:
        companion_summary = "Companion context evaluated causally across pressure/T/RH."

    duration_min = incident.duration_reports * 10
    headline = (
        f"[{incident.severity}] {incident.channel.title()} {incident.kind} ({incident.state}) — "
        f"measured {incident.measured:.2f} {unit} vs expected "
        f"[{incident.forecast_low:.2f}, {incident.forecast_high:.2f}] {unit} "
        f"(deviation {incident.deviation_native:+.2f} {unit}, duration {duration_min} min)."
    )

    revisions_fmt = [
        {
            "t": r.t.isoformat(),
            "from": r.from_state,
            "to": r.to_state,
            "reason": r.reason_code,
            "evidence": r.evidence,
        }
        for r in incident.revisions
    ]

    return {
        "incident_id": incident.id,
        "channel": incident.channel,
        "kind": incident.kind,
        "state": incident.state,
        "opened_at": incident.opened_at.isoformat(),
        "measured": round(incident.measured, 3),
        "unit": unit,
        "forecast_band": [round(incident.forecast_low, 3), round(incident.forecast_high, 3)],
        "deviation_native": round(incident.deviation_native, 3),
        "duration_reports": incident.duration_reports,
        "duration_minutes": duration_min,
        "anomaly_score": round(incident.anomaly_score, 4),
        "fault_confidence": round(incident.fault_confidence, 4),
        "severity": incident.severity,
        "companion_summary": companion_summary,
        "headline": headline,
        "revisions": revisions_fmt,
    }


def format_explanation_text(expl: dict[str, Any]) -> str:
    lines = [
        expl["headline"],
        (
            f"Scores -> anomaly_score={expl['anomaly_score']:.3f} | "
            f"fault_confidence={expl['fault_confidence']:.3f} | "
            f"severity={expl['severity']}"
        ),
        f"Context -> {expl['companion_summary']}",
        "Revisions:",
    ]
    for r in expl["revisions"]:
        lines.append(f"  - {r['t']}: {r['from']} -> {r['to']} [{r['reason']}] {r['evidence']}")
    return "\n".join(lines)
