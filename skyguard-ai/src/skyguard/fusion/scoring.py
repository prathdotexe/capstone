"""Separate anomaly score, fault confidence, and severity computation (Spec Section 10)."""

from __future__ import annotations

import json
import math
import pickle
from bisect import bisect_right
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from skyguard.types import Channel, Severity


class EmpiricalAnomalyScorer:
    """Maps raw fused detector scores onto [0, 1] via clean validation ECDF."""

    def __init__(self, sorted_ref: np.ndarray, ref_probs: np.ndarray, tail_scale: float) -> None:
        self.sorted_ref = np.asarray(sorted_ref, dtype=np.float64)
        self.ref_probs = np.asarray(ref_probs, dtype=np.float64)
        self.tail_scale = float(max(tail_scale, 1e-3))
        self._ref_list: list[float] = self.sorted_ref.tolist()
        self._prob_list: list[float] = self.ref_probs.tolist()
        self._n: int = len(self._ref_list)
        self._ref_max: float = self._ref_list[-1] if self._n > 0 else 1.0
        self._prob_max: float = self._prob_list[-1] if self._n > 0 else 0.99999

    @classmethod
    def fit(cls, clean_val_raw_scores: np.ndarray, max_points: int = 8000) -> "EmpiricalAnomalyScorer":
        arr = np.asarray(clean_val_raw_scores, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return cls(np.array([0.0, 1.0]), np.array([0.0, 0.99999]), 1.0)
        q_body = np.linspace(0.0, 0.98, 2000, endpoint=False)
        q_tail = np.linspace(0.98, 0.99999, min(max_points, 6000))
        probs = np.concatenate([q_body, q_tail])
        vals = np.quantile(arr, probs)
        q75, q25 = np.percentile(arr, [75, 25])
        tail_scale = max(float(q75 - q25), float(np.std(arr)), 1e-2)
        return cls(sorted_ref=vals, ref_probs=probs, tail_scale=tail_scale)

    def transform_scalar(self, val: float) -> float:
        n = self._n
        if n <= 1:
            return self._prob_max if val >= self._ref_max else 0.0
        idx = bisect_right(self._ref_list, val)
        if idx == 0:
            return 0.0
        if idx >= n:
            excess = (val - self._ref_max) / self.tail_scale
            tail_room = 1.0 - self._prob_max
            val_out = 1.0 - tail_room * math.exp(-excess)
            return min(max(val_out, 0.0), 1.0)
        x_lo = self._ref_list[idx - 1]
        x_hi = self._ref_list[idx]
        p_lo = self._prob_list[idx - 1]
        p_hi = self._prob_list[idx]
        denom = x_hi - x_lo
        frac = (val - x_lo) / denom if denom > 1e-12 else 0.0
        if frac < 0.0:
            frac = 0.0
        elif frac > 1.0:
            frac = 1.0
        return p_lo + frac * (p_hi - p_lo)

    def transform(self, raw_scores: np.ndarray | float) -> np.ndarray | float:
        if np.ndim(raw_scores) == 0:
            return self.transform_scalar(float(raw_scores))
        arr = np.atleast_1d(np.asarray(raw_scores, dtype=np.float64))
        n = len(self.sorted_ref)
        ref_max = self.sorted_ref[-1]
        if n <= 1:
            return np.where(arr >= ref_max, self._prob_max, 0.0)

        idx = np.searchsorted(self.sorted_ref, arr, side="right")
        out = np.empty_like(arr, dtype=np.float64)
        below = idx == 0
        above = idx >= n
        mid = (~below) & (~above)

        out[below] = 0.0
        if above.any():
            excess = (arr[above] - ref_max) / self.tail_scale
            out[above] = 1.0 - (1.0 - self._prob_max) * np.exp(-excess)
        if mid.any():
            i_hi = idx[mid]
            i_lo = i_hi - 1
            x_lo = self.sorted_ref[i_lo]
            x_hi = self.sorted_ref[i_hi]
            p_lo = self.ref_probs[i_lo]
            p_hi = self.ref_probs[i_hi]
            denom = np.maximum(x_hi - x_lo, 1e-12)
            frac = np.clip((arr[mid] - x_lo) / denom, 0.0, 1.0)
            out[mid] = p_lo + frac * (p_hi - p_lo)
        return np.clip(out, 0.0, 1.0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            sorted_ref=self.sorted_ref,
            ref_probs=self.ref_probs,
            tail_scale=np.array([self.tail_scale]),
        )

    @classmethod
    def load(cls, path: Path) -> "EmpiricalAnomalyScorer":
        data = np.load(path)
        probs = data["ref_probs"] if "ref_probs" in data else np.linspace(0.0, 1.0 - 1e-5, len(data["sorted_ref"]))
        return cls(
            sorted_ref=data["sorted_ref"],
            ref_probs=probs,
            tail_scale=float(data["tail_scale"][0]),
        )


CONFIDENCE_FEATURE_NAMES: list[str] = [
    "max_anomaly_score",
    "mean_anomaly_score",
    "max_seasonal_z",
    "max_lstm_full",
    "max_lstm_withheld",
    "companion_max_z",
    "companion_shrinkage",
    "duration_reports",
    "rule_hit_frac",
    "persistence_frac",
    "step_frac",
    "gap_or_replay_frac",
]


class FaultConfidenceModel:
    """Logistic calibrator trained on validation faults vs matched clean/weather controls."""

    def __init__(self, scaler: StandardScaler, clf: LogisticRegression) -> None:
        self.scaler = scaler
        self.clf = clf
        self._mean: list[float] = np.asarray(scaler.mean_, dtype=np.float64).tolist()
        self._scale: list[float] = [
            float(s) if float(s) > 1e-12 else 1.0
            for s in np.asarray(scaler.scale_, dtype=np.float64).tolist()
        ]
        self._coef: list[float] = np.asarray(clf.coef_[0], dtype=np.float64).tolist()
        self._intercept: float = float(clf.intercept_[0])
        self._n_feat: int = len(CONFIDENCE_FEATURE_NAMES)

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> "FaultConfidenceModel":
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(Xs, y)
        return cls(scaler=scaler, clf=clf)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = self.scaler.transform(arr)
        return self.clf.predict_proba(Xs)[:, 1]

    def predict_single(self, features: dict[str, float]) -> float:
        z = self._intercept
        mean = self._mean
        scale = self._scale
        coef = self._coef
        get_f = features.get
        for i, k in enumerate(CONFIDENCE_FEATURE_NAMES):
            val = float(get_f(k, 0.0))
            z += coef[i] * ((val - mean[i]) / scale[i])
        if z >= 35.0:
            return 1.0
        if z <= -35.0:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"scaler": self.scaler, "clf": self.clf}, f)

    @classmethod
    def load(cls, path: Path) -> "FaultConfidenceModel":
        with path.open("rb") as f:
            obj = pickle.load(f)
        return cls(scaler=obj["scaler"], clf=obj["clf"])


def compute_severity(
    channel: Channel,
    kind: str,
    deviation_z: float,
    duration_reports: int,
    default_cfg: dict[str, Any],
) -> Severity:
    """Rule-table severity strictly separated from anomaly_score and fault_confidence."""
    sev_cfg = default_cfg["severity"]
    importance = int(sev_cfg["channel_importance"].get(channel, 1))
    dur_med = int(sev_cfg["duration_thresholds_reports"]["medium"])
    dur_high = int(sev_cfg["duration_thresholds_reports"]["high"])
    dev_med = float(sev_cfg["deviation_scales"]["medium"])
    dev_high = float(sev_cfg["deviation_scales"]["high"])

    points = 0
    if importance >= 2:
        points += 1
    if deviation_z >= dev_high or kind in ("gap", "replay", "range"):
        points += 2
    elif deviation_z >= dev_med:
        points += 1

    if duration_reports >= dur_high:
        points += 2
    elif duration_reports >= dur_med:
        points += 1

    if points >= 4:
        return "High"
    if points >= 2:
        return "Medium"
    return "Low"


def fuse_raw_scores(
    seasonal_z: np.ndarray,
    iforest_raw: np.ndarray,
    lstm_score: np.ndarray,
    scales: dict[str, dict[str, float]],
    weights: dict[str, float],
    rules_score: np.ndarray | None = None,
    rules_weight: float = 0.0,
) -> np.ndarray:
    """Combine normalized detector raw scores using config fusion weights + log1p tail compression."""
    def _norm(arr: np.ndarray, name: str) -> np.ndarray:
        med = float(scales[name]["median"])
        mad = float(max(scales[name]["mad_scale"], 1e-3))
        return np.log1p(np.maximum(0.0, (arr - med) / mad))

    total = np.zeros_like(seasonal_z, dtype=np.float64)
    if weights.get("seasonal", 0.0) > 0.0:
        total += float(weights["seasonal"]) * _norm(seasonal_z, "seasonal")
    if weights.get("iforest", 0.0) > 0.0:
        total += float(weights["iforest"]) * _norm(iforest_raw, "iforest")
    if weights.get("lstm", 0.0) > 0.0:
        total += float(weights["lstm"]) * _norm(lstm_score, "lstm")
    if rules_score is not None and rules_weight > 0.0:
        r_pos = np.maximum(0.0, rules_score)
        total += float(rules_weight) * r_pos + 4.5 * np.maximum(0.0, r_pos - 0.95)
    return total


def fit_raw_detector_scales(
    seasonal_z_clean: np.ndarray,
    iforest_raw_clean: np.ndarray,
    lstm_score_clean: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute robust shift/scale from clean training-year detector scores."""
    out: dict[str, dict[str, float]] = {}
    for name, arr in (
        ("seasonal", seasonal_z_clean),
        ("iforest", iforest_raw_clean),
        ("lstm", lstm_score_clean),
    ):
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        med = float(np.median(a)) if len(a) else 0.0
        mad = float(np.median(np.abs(a - med))) if len(a) else 1.0
        q95_span = float(np.quantile(a, 0.95) - med) if len(a) else 0.5
        scale = max(1.4826 * mad, 0.5 * q95_span, 0.25)
        out[name] = {"median": med, "mad_scale": scale}
    return out


def save_raw_detector_scales(scales: dict[str, dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(scales, f, indent=2)


def load_raw_detector_scales(path: Path) -> dict[str, dict[str, float]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
