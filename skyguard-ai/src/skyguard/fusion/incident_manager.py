"""Explicit Incident Manager state machine with append-only revisions and baseline freeze."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from skyguard.fusion.scoring import FaultConfidenceModel, compute_severity
from skyguard.types import CHANNELS, Channel, Incident, Revision, State


@dataclass
class StepSignal:
    """Per-step detector evidence for one channel."""

    t: datetime
    channel: Channel
    measured: float
    anomaly_score: float
    forecast_low: float
    forecast_high: float
    forecast_mid: float
    seasonal_z: float
    lstm_full: float
    lstm_withheld: float
    rule_score: float
    rule_reason: str
    deviation_native: float
    deviation_z: float
    companion_max_z: float
    companion_shrinkage: float


@dataclass
class _ActiveTrack:
    incident: Incident
    kind_scores: dict[str, float] = field(default_factory=dict)
    max_seasonal_z: float = 0.0
    max_lstm_full: float = 0.0
    max_lstm_withheld: float = 0.0
    max_companion_z: float = 0.0
    max_shrinkage: float = 0.0
    max_dev_z: float = 0.0
    sum_anomaly: float = 0.0
    rule_hits: int = 0
    pers_hits: int = 0
    step_hits: int = 0
    gap_replay_hits: int = 0
    below_close_streak: int = 0
    peak_dev_z: float = 0.0
    last_dev_z: float = 0.0


def _classify_kind(sig: StepSignal) -> str:
    if sig.rule_reason == "GAP":
        return "gap"
    if sig.rule_reason in ("REPLAY", "OUT_OF_ORDER"):
        return "replay"
    if sig.rule_reason in ("PERSISTENCE", "PERSISTENCE_SATURATED"):
        return "frozen"
    if sig.rule_reason in ("STEP_LIMIT", "RANGE_LIMIT") or sig.rule_score >= 1.2:
        return "spike"
    if sig.lstm_full >= 1.5 or sig.seasonal_z >= 2.5:
        return "drift"
    return "unknown"


class IncidentManager:
    """Manages incidents, provisional revisions, refractory merging, and baseline freezing."""

    def __init__(
        self,
        threshold: float,
        default_cfg: dict[str, Any],
        confidence_model: FaultConfidenceModel | None = None,
        on_freeze_change: Callable[[Channel, bool], None] | None = None,
        provisional_revision_enabled: bool = True,
        freeze_enabled: bool = True,
    ) -> None:
        self.threshold = float(threshold)
        self.close_threshold = max(0.80 * self.threshold, 1.0 - 5.0 * (1.0 - self.threshold))
        self.default_cfg = default_cfg
        self.confidence_model = confidence_model
        self.on_freeze_change = on_freeze_change
        self.provisional_revision_enabled = provisional_revision_enabled
        self.freeze_enabled = freeze_enabled

        inc_cfg = default_cfg["incident"]
        self.evidence_windows: dict[str, int] = {
            k: int(v) for k, v in inc_cfg["evidence_window_reports"].items()
        }
        self.refractory_reports = int(inc_cfg["refractory_reports"])
        self.reversal_tol = float(inc_cfg["reversal_tolerance_scale"])
        self.companion_agree_z = float(inc_cfg["companion_agreement_z"])

        self._active: dict[Channel, _ActiveTrack | None] = {ch: None for ch in CHANNELS}
        self._refractory: dict[Channel, int] = {ch: 0 for ch in CHANNELS}
        self._seq: int = 0
        self.history: list[Incident] = []

    def reset(self) -> None:
        self._active = {ch: None for ch in CHANNELS}
        self._refractory = {ch: 0 for ch in CHANNELS}
        self._seq = 0
        self.history = []

    def _set_freeze(self, ch: Channel, frozen: bool) -> None:
        if self.freeze_enabled and self.on_freeze_change is not None:
            self.on_freeze_change(ch, frozen)

    def _compute_confidence(self, tr: _ActiveTrack) -> float:
        dur = max(tr.incident.duration_reports, 1)
        if self.confidence_model is None:
            # Calibrated heuristic fallback prior to validation fit
            base = 0.5 * tr.incident.anomaly_score + 0.3 * min(tr.max_lstm_full / 3.0, 1.0)
            if tr.gap_replay_hits > 0:
                base = max(base, 0.9)
            return float(min(max(base, 0.01), 0.99))

        feats = {
            "max_anomaly_score": tr.incident.anomaly_score,
            "mean_anomaly_score": tr.sum_anomaly / dur,
            "max_seasonal_z": tr.max_seasonal_z,
            "max_lstm_full": tr.max_lstm_full,
            "max_lstm_withheld": tr.max_lstm_withheld,
            "companion_max_z": tr.max_companion_z,
            "companion_shrinkage": tr.max_shrinkage,
            "duration_reports": float(dur),
            "rule_hit_frac": tr.rule_hits / dur,
            "persistence_frac": tr.pers_hits / dur,
            "step_frac": tr.step_hits / dur,
            "gap_or_replay_frac": tr.gap_replay_hits / dur,
        }
        return self.confidence_model.predict_single(feats)

    def _transition(
        self,
        tr: _ActiveTrack,
        t: datetime,
        to_state: State,
        reason_code: str,
        evidence: dict[str, Any],
    ) -> None:
        inc = tr.incident
        if inc.state == to_state:
            return
        rev = Revision(
            t=t,
            from_state=inc.state,
            to_state=to_state,
            reason_code=reason_code,
            evidence=evidence,
        )
        inc.revisions.append(rev)
        inc.state = to_state

    def step(self, signals: dict[Channel, StepSignal]) -> list[Incident]:
        """Process one timestamp across all 3 channels; returns active/updated incidents."""
        updated: list[Incident] = []

        for ch in CHANNELS:
            sig = signals[ch]
            if self._refractory[ch] > 0 and self._active[ch] is None:
                self._refractory[ch] -= 1

            is_hard_packet = (
                sig.rule_reason in ("GAP", "REPLAY", "OUT_OF_ORDER", "RANGE_LIMIT")
                and sig.rule_score >= 1.0
            )
            is_trigger = sig.anomaly_score >= self.threshold or is_hard_packet
            active = self._active[ch]

            if active is None:
                if is_trigger:
                    self._seq += 1
                    kind = _classify_kind(sig)
                    init_state: State = (
                        "OPEN_PROVISIONAL" if self.provisional_revision_enabled else "CONFIRMED_FAULT"
                    )
                    inc_id = f"INC-{self._seq:05d}-{ch[:1].upper()}"
                    sev = compute_severity(ch, kind, sig.deviation_z, 1, self.default_cfg)
                    rev = Revision(
                        t=sig.t,
                        from_state=None,
                        to_state=init_state,
                        reason_code=f"TRIGGER_{sig.rule_reason}",
                        evidence={
                            "anomaly_score": round(sig.anomaly_score, 4),
                            "deviation_z": round(sig.deviation_z, 3),
                            "companion_max_z": round(sig.companion_max_z, 3),
                            "lstm_full": round(sig.lstm_full, 3),
                        },
                    )
                    inc = Incident(
                        id=inc_id,
                        channel=ch,
                        kind=kind,
                        opened_at=sig.t,
                        state=init_state,
                        anomaly_score=float(sig.anomaly_score),
                        fault_confidence=0.5,
                        severity=sev,
                        measured=float(sig.measured),
                        forecast_low=float(sig.forecast_low),
                        forecast_high=float(sig.forecast_high),
                        deviation_native=float(sig.deviation_native),
                        duration_reports=1,
                        revisions=[rev],
                    )
                    tr = _ActiveTrack(
                        incident=inc,
                        max_seasonal_z=sig.seasonal_z,
                        max_lstm_full=sig.lstm_full,
                        max_lstm_withheld=sig.lstm_withheld,
                        max_companion_z=sig.companion_max_z,
                        max_shrinkage=sig.companion_shrinkage,
                        max_dev_z=sig.deviation_z,
                        sum_anomaly=sig.anomaly_score,
                        rule_hits=1 if sig.rule_score >= 1.0 else 0,
                        pers_hits=1 if sig.rule_reason in ("PERSISTENCE", "PERSISTENCE_SATURATED") else 0,
                        step_hits=1 if sig.rule_reason in ("STEP_LIMIT", "RANGE_LIMIT") else 0,
                        gap_replay_hits=1 if sig.rule_reason in ("GAP", "REPLAY", "OUT_OF_ORDER") else 0,
                        peak_dev_z=sig.deviation_z,
                        last_dev_z=sig.deviation_z,
                    )
                    inc.fault_confidence = self._compute_confidence(tr)
                    self._active[ch] = tr
                    self.history.append(inc)
                    self._set_freeze(ch, True)

                    # Immediate promotion for unambiguous packet/range anomalies
                    if init_state == "OPEN_PROVISIONAL" and sig.rule_reason in (
                        "GAP",
                        "REPLAY",
                        "OUT_OF_ORDER",
                        "RANGE_LIMIT",
                    ):
                        self._transition(
                            tr,
                            sig.t,
                            "CONFIRMED_FAULT",
                            f"IMMEDIATE_{sig.rule_reason}",
                            {"rule_score": round(sig.rule_score, 3)},
                        )
                    updated.append(inc)
                continue

            # Update existing active incident
            inc = active.incident
            inc.duration_reports += 1
            inc.anomaly_score = max(inc.anomaly_score, float(sig.anomaly_score))
            if abs(sig.deviation_z) >= active.max_dev_z:
                inc.measured = float(sig.measured)
                inc.forecast_low = float(sig.forecast_low)
                inc.forecast_high = float(sig.forecast_high)
                inc.deviation_native = float(sig.deviation_native)
            active.max_seasonal_z = max(active.max_seasonal_z, sig.seasonal_z)
            active.max_lstm_full = max(active.max_lstm_full, sig.lstm_full)
            active.max_lstm_withheld = max(active.max_lstm_withheld, sig.lstm_withheld)
            active.max_companion_z = max(active.max_companion_z, sig.companion_max_z)
            active.max_shrinkage = max(active.max_shrinkage, sig.companion_shrinkage)
            active.max_dev_z = max(active.max_dev_z, sig.deviation_z)
            active.sum_anomaly += sig.anomaly_score
            active.last_dev_z = sig.deviation_z
            if sig.rule_score >= 1.0:
                active.rule_hits += 1
            if sig.rule_reason in ("PERSISTENCE", "PERSISTENCE_SATURATED"):
                active.pers_hits += 1
            if sig.rule_reason in ("STEP_LIMIT", "RANGE_LIMIT"):
                active.step_hits += 1
            if sig.rule_reason in ("GAP", "REPLAY", "OUT_OF_ORDER"):
                active.gap_replay_hits += 1

            # Upgrade kind if stronger signature emerges
            new_kind = _classify_kind(sig)
            if inc.kind == "unknown" and new_kind != "unknown":
                inc.kind = new_kind
            elif new_kind in ("gap", "replay", "frozen") and inc.kind in ("spike", "unknown"):
                inc.kind = new_kind

            inc.fault_confidence = self._compute_confidence(active)
            inc.severity = compute_severity(
                ch, inc.kind, active.max_dev_z, inc.duration_reports, self.default_cfg
            )

            # Evaluate state transition from OPEN_PROVISIONAL
            ev_win = self.evidence_windows.get(inc.kind, self.evidence_windows["unknown"])
            if inc.state == "OPEN_PROVISIONAL" and self.provisional_revision_enabled:
                hard_fault = active.gap_replay_hits > 0 or sig.rule_reason == "RANGE_LIMIT"
                sat_rh = sig.rule_reason == "PERSISTENCE_SATURATED" and active.pers_hits >= 3
                companions_co_moving = (
                    active.max_companion_z >= self.companion_agree_z
                    and active.max_lstm_full < 1.5
                )
                natural_reversal = (
                    inc.kind == "spike"
                    and inc.duration_reports >= 3
                    and sig.deviation_z <= self.reversal_tol
                    and active.max_companion_z >= 0.8 * self.companion_agree_z
                )

                if hard_fault or (
                    active.pers_hits >= self.default_cfg["rules"]["persistence_steps"][ch]
                    and not sat_rh
                ):
                    self._transition(
                        active,
                        sig.t,
                        "CONFIRMED_FAULT",
                        "PERSISTENT_OR_PACKET_FAULT",
                        {
                            "duration_reports": inc.duration_reports,
                            "max_lstm_full": round(active.max_lstm_full, 3),
                            "companion_max_z": round(active.max_companion_z, 3),
                        },
                    )
                elif sat_rh or companions_co_moving or natural_reversal:
                    reason = (
                        "SATURATED_HUMIDITY_PLATEAU"
                        if sat_rh
                        else ("COMPANION_WEATHER_AGREEMENT" if companions_co_moving else "RAPID_WEATHER_REVERSAL")
                    )
                    self._transition(
                        active,
                        sig.t,
                        "RECLASSIFIED_WEATHER",
                        reason,
                        {
                            "duration_reports": inc.duration_reports,
                            "max_lstm_full": round(active.max_lstm_full, 3),
                            "companion_max_z": round(active.max_companion_z, 3),
                            "confidence": round(inc.fault_confidence, 3),
                        },
                    )
                elif inc.duration_reports >= ev_win:
                    if active.max_lstm_full >= 1.0 or inc.fault_confidence >= 0.55:
                        self._transition(
                            active,
                            sig.t,
                            "CONFIRMED_FAULT",
                            "LOCALISED_RESIDUAL_PERSISTED",
                            {
                                "duration_reports": inc.duration_reports,
                                "max_lstm_full": round(active.max_lstm_full, 3),
                                "companion_max_z": round(active.max_companion_z, 3),
                                "confidence": round(inc.fault_confidence, 3),
                            },
                        )
                    else:
                        self._transition(
                            active,
                            sig.t,
                            "RECLASSIFIED_WEATHER",
                            "EXPLAINED_BY_CONTEXT",
                            {
                                "duration_reports": inc.duration_reports,
                                "max_lstm_full": round(active.max_lstm_full, 3),
                                "companion_max_z": round(active.max_companion_z, 3),
                            },
                        )

            # Check refractory close condition
            if not is_trigger and sig.anomaly_score < self.close_threshold:
                active.below_close_streak += 1
            else:
                active.below_close_streak = 0

            if active.below_close_streak >= self.refractory_reports:
                if inc.state == "OPEN_PROVISIONAL":
                    # Short unconfirmed transient -> weather unless hard
                    to_st: State = (
                        "CONFIRMED_FAULT" if active.gap_replay_hits > 0 else "RECLASSIFIED_WEATHER"
                    )
                    self._transition(
                        active,
                        sig.t,
                        to_st,
                        "TRANSIENT_CLEARED",
                        {"duration_reports": inc.duration_reports},
                    )
                self._transition(
                    active,
                    sig.t,
                    "CLOSED",
                    "RETURNED_TO_BAND",
                    {"below_close_streak": active.below_close_streak},
                )
                self._set_freeze(ch, False)
                self._active[ch] = None
                self._refractory[ch] = self.refractory_reports

            updated.append(inc)

        return updated
