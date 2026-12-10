"""Causal trailing-window and cross-channel feature engineering."""

from skyguard.features.builder import (
    FEATURE_COLUMNS,
    StreamingFeatureExtractor,
    compute_features_batch,
    magnus_dew_point,
)

__all__ = [
    "FEATURE_COLUMNS",
    "StreamingFeatureExtractor",
    "compute_features_batch",
    "magnus_dew_point",
]
