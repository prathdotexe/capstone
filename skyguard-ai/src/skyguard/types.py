"""Core interface contracts for SkyGuard AI (Spec Section 16)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional, Sequence

Channel = Literal["temperature", "pressure", "humidity"]
CHANNELS: tuple[Channel, ...] = ("temperature", "pressure", "humidity")

State = Literal[
    "OPEN_PROVISIONAL",
    "CONFIRMED_FAULT",
    "RECLASSIFIED_WEATHER",
    "CLOSED",
]
Severity = Literal["Low", "Medium", "High"]


@dataclass
class Reading:
    """Single 10-minute station reading at arrival time t."""

    t: datetime
    values: dict[Channel, Optional[float]]
    flags: set[str] = field(default_factory=set)
    dew_point: Optional[float] = None


@dataclass
class DetectorOutput:
    """Single detector score for a channel at time t."""

    channel: Channel
    score: float
    reason_code: str
    forecast_low: Optional[float] = None
    forecast_high: Optional[float] = None
    forecast_mid: Optional[float] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Revision:
    """Append-only state transition record on an Incident."""

    t: datetime
    from_state: Optional[State]
    to_state: State
    reason_code: str
    evidence: dict = field(default_factory=dict)


@dataclass
class Incident:
    """Reviewable, revisable anomaly incident."""

    id: str
    channel: Channel
    kind: str
    opened_at: datetime
    state: State
    anomaly_score: float
    fault_confidence: float
    severity: Severity
    measured: float
    forecast_low: float
    forecast_high: float
    deviation_native: float
    duration_reports: int
    revisions: list[Revision] = field(default_factory=list)


class History:
    """Strictly causal view of past and current readings (index <= current_idx)."""

    def __init__(self, readings: Sequence[Reading], current_idx: Optional[int] = None) -> None:
        self._readings = readings
        if current_idx is None:
            self._current_idx = len(readings) - 1
        else:
            if current_idx < -1 or current_idx >= len(readings):
                raise IndexError(f"current_idx {current_idx} out of bounds for {len(readings)}")
            self._current_idx = current_idx

    def __len__(self) -> int:
        return self._current_idx + 1

    @property
    def current_idx(self) -> int:
        return self._current_idx

    def __getitem__(self, idx: int | slice) -> Reading | list[Reading]:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._current_idx + 1)
            if idx.stop is not None and idx.stop > self._current_idx + 1:
                raise IndexError("Causal violation: attempted slice into future readings")
            return [self._readings[i] for i in range(start, stop, step)]
        resolved = self._current_idx + 1 + idx if idx < 0 else idx
        if resolved > self._current_idx:
            raise IndexError(
                f"Causal violation: requested index {idx} > current_idx {self._current_idx}"
            )
        if resolved < 0:
            raise IndexError(f"Index {idx} out of range")
        return self._readings[resolved]

    def tail(self, n: int) -> list[Reading]:
        if n <= 0 or self._current_idx < 0:
            return []
        start = max(0, self._current_idx - n + 1)
        return [self._readings[i] for i in range(start, self._current_idx + 1)]


class Detector:
    """Base detector contract."""

    def update(self, reading: Reading, history: History) -> list[DetectorOutput]:
        raise NotImplementedError
