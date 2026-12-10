"""Budget calibration, event-level metrics (no point adjustment), and calibration curves."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss

from skyguard.types import CHANNELS, Channel, Incident


def count_merged_incidents_matrix(
    trigger_mask: np.ndarray,
    refractory_reports: int,
) -> int:
    """Count refractory-merged incidents across channels (T x C boolean mask)."""
    mask = np.asarray(trigger_mask, dtype=bool)
    if mask.ndim == 1:
        mask = mask[:, None]
    n_steps, n_ch = mask.shape
    total = 0
    for c in range(n_ch):
        col = mask[:, c]
        active = False
        below = 0
        for t in range(n_steps):
            if col[t]:
                if not active:
                    total += 1
                    active = True
                below = 0
            elif active:
                below += 1
                if below >= refractory_reports:
                    active = False
                    below = 0
    return total


def calibrate_threshold(
    clean_scores: np.ndarray,
    target_per_1000h: float,
    cadence_minutes: float = 10.0,
    refractory_reports: int = 6,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Find lowest threshold whose incident false-alert rate <= target_per_1000h on clean validation."""
    scores = np.asarray(clean_scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]
    if valid_mask is not None:
        scores = scores[np.asarray(valid_mask, dtype=bool)]

    n_rows = len(scores)
    station_hours = max(n_rows * cadence_minutes / 60.0, 1e-6)
    target_incidents = target_per_1000h * (station_hours / 1000.0)

    flat = scores[np.isfinite(scores)]
    if len(flat) == 0:
        return {"threshold": 1.0, "val_incidents": 0, "val_rate_per_1000h": 0.0}

    lo = float(np.quantile(flat, 0.90))
    hi = float(np.max(flat)) + 1e-6

    # Check if even hi exceeds target (e.g. tied max scores)
    best_thr = hi
    best_cnt = count_merged_incidents_matrix(scores >= hi, refractory_reports)

    # Binary search for lowest threshold achieving count <= target_incidents
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        cnt = count_merged_incidents_matrix(scores >= mid, refractory_reports)
        if cnt <= target_incidents:
            best_thr = mid
            best_cnt = cnt
            hi = mid
        else:
            lo = mid

    # Fine-check just above lo in case of exact boundary
    rate = best_cnt * (1000.0 / station_hours)
    return {
        "threshold": float(best_thr),
        "val_incidents": int(best_cnt),
        "val_station_hours": float(station_hours),
        "val_rate_per_1000h": float(rate),
    }


def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score and binned reliability curve."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(yt, yp)) if len(yt) > 0 else 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            m = (yp >= lo) & (yp <= hi)
        else:
            m = (yp >= lo) & (yp < hi)
        if m.any():
            bins.append(
                {
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "count": int(m.sum()),
                    "mean_pred": float(yp[m].mean()),
                    "frac_pos": float(yt[m].mean()),
                }
            )
    return {"brier_score": brier, "bins": bins}


def event_metrics(
    events: list[dict[str, Any]],
    controls: list[dict[str, Any]],
    incidents: list[Incident],
    ts_to_idx: dict[str, int],
    detection_window_reports: int = 6,
    cadence_minutes: float = 10.0,
    total_station_hours: float = 1.0,
    point_labels: np.ndarray | None = None,
    point_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute honest event-level metrics with ZERO point adjustment."""
    inc_records: list[dict[str, Any]] = []
    for inc in incidents:
        ts_key = inc.opened_at.isoformat()
        opened_idx = ts_to_idx.get(ts_key, -1)
        first_rev = inc.revisions[0] if inc.revisions else None
        final_rev = None
        for r in inc.revisions:
            if r.to_state in ("CONFIRMED_FAULT", "RECLASSIFIED_WEATHER"):
                final_rev = r
                break
        rev_delay = None
        if first_rev is not None and final_rev is not None:
            rev_idx = ts_to_idx.get(final_rev.t.isoformat(), opened_idx)
            rev_delay = max(0, rev_idx - opened_idx)

        inc_records.append(
            {
                "incident": inc,
                "channel": inc.channel,
                "opened_idx": opened_idx,
                "state": inc.state,
                "was_confirmed": any(r.to_state == "CONFIRMED_FAULT" for r in inc.revisions),
                "was_reclassified": any(
                    r.to_state == "RECLASSIFIED_WEATHER" for r in inc.revisions
                ),
                "started_provisional": (
                    first_rev is not None and first_rev.to_state == "OPEN_PROVISIONAL"
                ),
                "rev_delay_reports": rev_delay,
            }
        )

    matched_inc_ids: set[str] = set()
    detected_flags: list[bool] = []
    early_detected_flags: list[bool] = []
    delays: list[int] = []
    localised_hits: list[bool] = []
    by_type: dict[str, list[dict[str, Any]]] = {}

    for ev in events:
        s = int(ev["start_idx"])
        e = int(ev["end_idx"])
        ch = str(ev["channel"])
        ftype = str(ev["fault_type"])

        # Alert starting within [start_idx, end_idx + detection_window_reports]
        win_end = e + detection_window_reports
        early_end = s + detection_window_reports

        matching = [
            rec
            for rec in inc_records
            if s <= rec["opened_idx"] <= win_end
        ]
        # Prefer first matching incident on same channel if simultaneous, else earliest opened
        matching.sort(key=lambda r: (r["opened_idx"], 0 if r["channel"] == ch else 1))
        detected = len(matching) > 0
        detected_flags.append(detected)

        early_det = any(s <= rec["opened_idx"] <= early_end for rec in inc_records)
        early_detected_flags.append(early_det)

        delay = None
        loc_ok = None
        if detected:
            first = matching[0]
            delay = int(first["opened_idx"] - s)
            delays.append(delay)
            loc_ok = first["channel"] == ch
            localised_hits.append(loc_ok)
            for rec in matching:
                matched_inc_ids.add(rec["incident"].id)

        by_type.setdefault(ftype, []).append(
            {
                "detected": detected,
                "early_detected": early_det,
                "delay_reports": delay,
                "localised": loc_ok,
            }
        )

    # Control retention: control window has NO confirmed fault starting inside it
    ctrl_retained = 0
    wx_retained = 0
    wx_total = 0
    for ctrl in controls:
        cs = int(ctrl["start_idx"])
        ce = int(ctrl["end_idx"]) + detection_window_reports
        bad = any(
            cs <= rec["opened_idx"] <= ce and rec["was_confirmed"]
            for rec in inc_records
        )
        if not bad:
            ctrl_retained += 1
        if ctrl.get("is_rapid_weather"):
            wx_total += 1
            if not bad:
                wx_retained += 1

    # Unmatched false alerts (not overlapping any fault event window)
    false_alerts_total = [
        rec for rec in inc_records if rec["incident"].id not in matched_inc_ids
    ]
    false_alerts_confirmed = [rec for rec in false_alerts_total if rec["was_confirmed"]]

    # Revision correctness
    fault_matched_recs = [
        rec for rec in inc_records if rec["incident"].id in matched_inc_ids
    ]
    prov_fault_recs = [r for r in fault_matched_recs if r["started_provisional"]]
    prov_false_recs = [r for r in false_alerts_total if r["started_provisional"]]
    rev_delays = [
        r["rev_delay_reports"]
        for r in inc_records
        if r["rev_delay_reports"] is not None and r["started_provisional"]
    ]

    by_type_summary: dict[str, dict[str, Any]] = {}
    for ftype, items in by_type.items():
        det_items = [it for it in items if it["detected"]]
        by_type_summary[ftype] = {
            "count": len(items),
            "detected": len(det_items),
            "recall": len(det_items) / max(len(items), 1),
            "early_recall": sum(1 for it in items if it["early_detected"]) / max(len(items), 1),
            "median_delay_reports": (
                float(np.median([it["delay_reports"] for it in det_items]))
                if det_items
                else None
            ),
            "localisation_accuracy": (
                sum(1 for it in det_items if it["localised"]) / len(det_items)
                if det_items
                else None
            ),
        }

    point_pr_auc = None
    if point_labels is not None and point_scores is not None and len(np.unique(point_labels)) > 1:
        point_pr_auc = float(average_precision_score(point_labels, point_scores))

    n_ev = max(len(events), 1)
    n_ctrl = max(len(controls), 1)
    return {
        "n_events": len(events),
        "n_detected": int(sum(detected_flags)),
        "event_recall": float(sum(detected_flags) / n_ev),
        "early_window_recall": float(sum(early_detected_flags) / n_ev),
        "median_delay_reports": float(np.median(delays)) if delays else None,
        "iqr_delay_reports": (
            float(np.percentile(delays, 75) - np.percentile(delays, 25)) if delays else None
        ),
        "median_delay_minutes": float(np.median(delays) * cadence_minutes) if delays else None,
        "localisation_accuracy": (
            float(sum(localised_hits) / len(localised_hits)) if localised_hits else 0.0
        ),
        "control_retention": float(ctrl_retained / n_ctrl),
        "weather_control_retention": float(wx_retained / wx_total) if wx_total > 0 else 1.0,
        "false_alerts_all_opened": len(false_alerts_total),
        "false_alerts_confirmed": len(false_alerts_confirmed),
        "false_alert_rate_opened_per_1000h": float(
            len(false_alerts_total) * (1000.0 / max(total_station_hours, 1e-6))
        ),
        "false_alert_rate_confirmed_per_1000h": float(
            len(false_alerts_confirmed) * (1000.0 / max(total_station_hours, 1e-6))
        ),
        "provisional_fault_confirm_rate": (
            float(sum(1 for r in prov_fault_recs if r["was_confirmed"]) / len(prov_fault_recs))
            if prov_fault_recs
            else None
        ),
        "provisional_nonfault_reclass_rate": (
            float(sum(1 for r in prov_false_recs if r["was_reclassified"]) / len(prov_false_recs))
            if prov_false_recs
            else None
        ),
        "median_revision_delay_reports": float(np.median(rev_delays)) if rev_delays else None,
        "point_pr_auc_reference_only": point_pr_auc,
        "by_fault_type": by_type_summary,
    }


def channel_score_matrix_from_dict(
    per_ch_scores: dict[Channel, np.ndarray],
) -> np.ndarray:
    return np.column_stack([per_ch_scores[ch] for ch in CHANNELS])
