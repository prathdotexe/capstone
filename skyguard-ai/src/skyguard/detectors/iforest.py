"""Detector 2 (part 2): Causal Isolation Forest on trailing features (Spec Section 9)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from skyguard.features.builder import FEATURE_COLUMNS, StreamingFeatureExtractor
from skyguard.types import CHANNELS, Channel, Detector, DetectorOutput, History, Reading

CROSS_CHANNEL_COLS = {
    "temp_rh_step_sign_agree",
    "p_t_step_diff",
    "p_t_step_abs_ratio",
    "dew_point_spread",
}
EXCLUDED_FROM_IFOREST = {"flag_replay", "flag_imputed"}


def select_iforest_columns(include_cross_channel: bool = True) -> list[str]:
    cols = [c for c in FEATURE_COLUMNS if c not in EXCLUDED_FROM_IFOREST]
    if not include_cross_channel:
        cols = [c for c in cols if c not in CROSS_CHANNEL_COLS]
    return cols


class IsolationForestDetector(Detector):
    """Multivariate trailing-feature Isolation Forest detector."""

    def __init__(
        self,
        model: IsolationForest,
        scaler: RobustScaler,
        feature_cols: list[str],
        fill_medians: dict[str, float],
        robust_scales: dict[Channel, dict[str, float]],
        default_cfg: dict[str, Any],
        channels_cfg: dict[str, Any],
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.feature_cols = feature_cols
        self.fill_medians = fill_medians
        self.robust_scales = robust_scales
        self.default_cfg = default_cfg
        self.channels_cfg = channels_cfg
        self._extractor = StreamingFeatureExtractor(robust_scales, default_cfg, channels_cfg)

    def reset_state(self) -> None:
        self._extractor.reset_segment()
        self._extractor._prev_ts = None
        self._extractor._prev_observed_ts = None

    @classmethod
    def fit(
        cls,
        df_clean: pd.DataFrame,
        feats_df: pd.DataFrame,
        robust_scales: dict[Channel, dict[str, float]],
        default_cfg: dict[str, Any],
        channels_cfg: dict[str, Any],
        include_cross_channel: bool = True,
    ) -> "IsolationForestDetector":
        feature_cols = select_iforest_columns(include_cross_channel=include_cross_channel)
        train_mask = (
            (df_clean["split"] == "train")
            & (~df_clean["exclude_from_fit"])
            & (~df_clean["flag_long_gap"])
        )
        X_df = feats_df.loc[train_mask, feature_cols].dropna()
        fill_medians = {c: float(X_df[c].median()) for c in feature_cols}
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_df.to_numpy(dtype=np.float64))

        if_cfg = default_cfg["iforest"]
        model = IsolationForest(
            n_estimators=int(if_cfg["n_estimators"]),
            contamination=if_cfg["contamination"],
            random_state=int(if_cfg["random_state"]),
            n_jobs=1,
        )
        model.fit(X_scaled)
        return cls(
            model=model,
            scaler=scaler,
            feature_cols=feature_cols,
            fill_medians=fill_medians,
            robust_scales=robust_scales,
            default_cfg=default_cfg,
            channels_cfg=channels_cfg,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "scaler": self.scaler,
                    "feature_cols": self.feature_cols,
                    "fill_medians": self.fill_medians,
                    "robust_scales": self.robust_scales,
                    "default_cfg": self.default_cfg,
                    "channels_cfg": self.channels_cfg,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path) -> "IsolationForestDetector":
        with path.open("rb") as f:
            p = pickle.load(f)
        return cls(**p)

    def score_features_df(self, feats_df: pd.DataFrame) -> np.ndarray:
        sub = feats_df[self.feature_cols]
        valid = ~sub.isna().any(axis=1)
        scores = np.zeros(len(feats_df), dtype=np.float64)
        if valid.any():
            X_scaled = self.scaler.transform(sub.loc[valid].to_numpy(dtype=np.float64))
            scores[valid.to_numpy()] = -self.model.decision_function(X_scaled)
        return scores

    def score_feature_dict(self, feat: dict[str, float]) -> float:
        vec = np.array([feat.get(c, np.nan) for c in self.feature_cols], dtype=np.float64)
        if np.isnan(vec).any():
            for idx, c in enumerate(self.feature_cols):
                if np.isnan(vec[idx]):
                    vec[idx] = self.fill_medians[c]
        X_scaled = self.scaler.transform(vec.reshape(1, -1))
        return float(-self.model.decision_function(X_scaled)[0])

    def update(self, reading: Reading, history: History) -> list[DetectorOutput]:
        feat = self._extractor.update(reading)
        if any(reading.values.get(ch) is None for ch in CHANNELS):
            return [
                DetectorOutput(channel=ch, score=0.0, reason_code="IFOREST_MISSING")
                for ch in CHANNELS
            ]
        raw_score = self.score_feature_dict(feat)
        return [
            DetectorOutput(
                channel=ch,
                score=raw_score,
                reason_code="IFOREST_MULTIVARIATE",
                metadata={"iforest_raw": raw_score},
            )
            for ch in CHANNELS
        ]
