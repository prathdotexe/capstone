"""Detector 3: Per-channel causal quantile LSTM with companion-channel withholding."""

from __future__ import annotations

import json
import random
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger

from skyguard.types import CHANNELS, Channel, Detector, DetectorOutput, History, Reading


def set_deterministic_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pinball_loss(preds: torch.Tensor, target: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
    losses = []
    for idx, q in enumerate(quantiles):
        err = target - preds[:, idx]
        losses.append(torch.maximum(q * err, (q - 1.0) * err))
    return torch.stack(losses, dim=-1).mean()


class QuantileLSTMNet(nn.Module):
    """Causal 1-layer LSTM predicting ordered [q05, q50, q95] quantiles."""

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        raw = self.head(out[:, -1, :])
        q50 = raw[:, 1:2]
        lo_delta = torch.nn.functional.softplus(raw[:, 0:1]) + 1e-4
        hi_delta = torch.nn.functional.softplus(raw[:, 2:3]) + 1e-4
        return torch.cat([q50 - lo_delta, q50, q50 + hi_delta], dim=-1)


def _time_enc_arrays(ts: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hour_frac = (ts.dt.hour + ts.dt.minute / 60.0).to_numpy(dtype=np.float32)
    doy = ts.dt.day_of_year.to_numpy(dtype=np.float32)
    h_ang = 2.0 * np.pi * hour_frac / 24.0
    d_ang = 2.0 * np.pi * (doy - 1.0) / 365.25
    return np.sin(h_ang), np.cos(h_ang), np.sin(d_ang), np.cos(d_ang)


class CausalLSTMDetector(Detector):
    """Per-channel causal LSTM detector supporting companion-channel withholding."""

    def __init__(
        self,
        models: dict[Channel, QuantileLSTMNet],
        norm_stats: dict[Channel, dict[str, float]],
        resolutions: dict[Channel, float],
        window: int,
        quantiles: list[float],
        cadence_minutes: float,
        max_interp_steps: int,
    ) -> None:
        self.models = models
        for m in self.models.values():
            m.eval()
        self.norm_stats = norm_stats
        self.resolutions = resolutions
        self.window = window
        self.quantiles = quantiles
        self.cadence_minutes = cadence_minutes
        self.max_interp_steps = max_interp_steps
        self._buf: deque[np.ndarray] = deque(maxlen=window)
        self._prev_ts: datetime | None = None

    def reset_state(self) -> None:
        self._buf.clear()
        self._prev_ts = None

    @classmethod
    def fit_channel(
        cls,
        df_clean: pd.DataFrame,
        default_cfg: dict[str, Any],
        channels_cfg: dict[str, Any],
        channel: Channel,
    ) -> tuple[QuantileLSTMNet, dict[Channel, dict[str, float]], dict[Channel, float]]:
        lstm_cfg = default_cfg["lstm"]
        seed = int(lstm_cfg["seed"])
        set_deterministic_seeds(seed)
        torch.set_num_threads(2)

        fit_year = int(default_cfg["splits"]["fault_free_fit_year"])
        fit_df = (
            df_clean[
                (df_clean["split"] == "train")
                & (df_clean["ts"].dt.year == fit_year)
                & (~df_clean["exclude_from_fit"])
                & (~df_clean["flag_long_gap"])
            ]
            .reset_index(drop=True)
            .copy()
        )

        window = int(lstm_cfg["window"])
        train_stride = int(lstm_cfg.get("train_stride", 1))
        hidden = int(lstm_cfg["hidden"])
        epochs = int(lstm_cfg["epochs"])
        batch_size = int(lstm_cfg["batch"])
        lr = float(lstm_cfg["lr"])
        patience = int(lstm_cfg["patience"])
        comp_dropout = float(lstm_cfg["companion_dropout"])
        quantiles = [float(q) for q in lstm_cfg["quantiles"]]

        norm_stats: dict[Channel, dict[str, float]] = {}
        resolutions: dict[Channel, float] = {}
        for ch in CHANNELS:
            vals = fit_df[ch].to_numpy(dtype=np.float64)
            norm_stats[ch] = {
                "mean": float(np.nanmean(vals)),
                "std": float(max(np.nanstd(vals), 1e-6)),
            }
            resolutions[ch] = float(channels_cfg["channels"][ch]["resolution"])

        h_sin, h_cos, d_sin, d_cos = _time_enc_arrays(fit_df["ts"])
        z_cols = {
            ch: ((fit_df[ch].to_numpy(dtype=np.float32) - norm_stats[ch]["mean"])
                 / norm_stats[ch]["std"])
            for ch in CHANNELS
        }
        seg_ids = fit_df["segment_id"].to_numpy()
        n = len(fit_df)
        valid_idx = [
            idx
            for idx in range(window, n)
            if seg_ids[idx] == seg_ids[idx - window]
            and not any(np.isnan(z_cols[c][idx - window : idx + 1]).any() for c in CHANNELS)
        ]
        valid_idx_arr = np.asarray(valid_idx, dtype=np.int64)
        split_pt = int(0.85 * len(valid_idx_arr))
        tr_indices = valid_idx_arr[:split_pt:train_stride]
        va_indices = valid_idx_arr[split_pt + window :: train_stride]

        companions = [c for c in CHANNELS if c != channel]

        def _build_windows(indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
            m = len(indices)
            X = np.zeros((m, window, 9), dtype=np.float32)
            y = np.zeros(m, dtype=np.float32)
            for row_i, idx in enumerate(indices):
                sl = slice(idx - window, idx)
                X[row_i, :, 0] = z_cols[channel][sl]
                X[row_i, :, 1] = z_cols[companions[0]][sl]
                X[row_i, :, 2] = z_cols[companions[1]][sl]
                X[row_i, :, 3] = 1.0
                X[row_i, :, 4] = 1.0
                X[row_i, :, 5] = h_sin[sl]
                X[row_i, :, 6] = h_cos[sl]
                X[row_i, :, 7] = d_sin[sl]
                X[row_i, :, 8] = d_cos[sl]
                y[row_i] = z_cols[channel][idx]
            return torch.from_numpy(X), torch.from_numpy(y)

        X_tr, y_tr = _build_windows(tr_indices)
        X_va, y_va = _build_windows(va_indices)

        net = QuantileLSTMNet(input_dim=9, hidden_dim=hidden)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        best_val = float("inf")
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
        wait = 0
        n_tr = len(X_tr)
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed)

        for ep in range(epochs):
            net.train()
            perm = torch.randperm(n_tr, generator=gen)
            for b_start in range(0, n_tr, batch_size):
                b_idx = perm[b_start : b_start + batch_size]
                xb = X_tr[b_idx].clone()
                yb = y_tr[b_idx]
                keep1 = torch.from_numpy((rng.random(len(xb)) >= comp_dropout).astype(np.float32))
                keep2 = torch.from_numpy((rng.random(len(xb)) >= comp_dropout).astype(np.float32))
                xb[:, :, 1] *= keep1.view(-1, 1)
                xb[:, :, 3] *= keep1.view(-1, 1)
                xb[:, :, 2] *= keep2.view(-1, 1)
                xb[:, :, 4] *= keep2.view(-1, 1)

                opt.zero_grad()
                loss = pinball_loss(net(xb), yb, quantiles)
                loss.backward()
                opt.step()

            net.eval()
            va_loss_sum = 0.0
            with torch.no_grad():
                for b_start in range(0, len(X_va), 1024):
                    xb = X_va[b_start : b_start + 1024]
                    yb = y_va[b_start : b_start + 1024]
                    va_loss_sum += float(pinball_loss(net(xb), yb, quantiles).item()) * len(xb)
            va_loss = va_loss_sum / max(len(X_va), 1)
            if va_loss < best_val - 1e-5:
                best_val = va_loss
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    logger.info(
                        "LSTM [{}] early stop at epoch {} (best_val={:.5f})",
                        channel,
                        ep + 1,
                        best_val,
                    )
                    break

        net.load_state_dict(best_state)
        net.eval()
        logger.info("Trained causal LSTM [{}] (best_val={:.5f})", channel, best_val)
        return net, norm_stats, resolutions

    @classmethod
    def fit(
        cls,
        df_clean: pd.DataFrame,
        default_cfg: dict[str, Any],
        channels_cfg: dict[str, Any],
    ) -> "CausalLSTMDetector":
        models: dict[Channel, QuantileLSTMNet] = {}
        norm_stats: dict[Channel, dict[str, float]] = {}
        resolutions: dict[Channel, float] = {}
        for ch in CHANNELS:
            net, ns, res = cls.fit_channel(df_clean, default_cfg, channels_cfg, ch)
            models[ch] = net
            norm_stats = ns
            resolutions = res
        lstm_cfg = default_cfg["lstm"]
        return cls(
            models=models,
            norm_stats=norm_stats,
            resolutions=resolutions,
            window=int(lstm_cfg["window"]),
            quantiles=[float(q) for q in lstm_cfg["quantiles"]],
            cadence_minutes=float(default_cfg["dataset"]["cadence_minutes"]),
            max_interp_steps=int(default_cfg["features"]["max_interpolated_gap_steps"]),
        )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "norm_stats": self.norm_stats,
            "resolutions": self.resolutions,
            "window": self.window,
            "quantiles": self.quantiles,
            "cadence_minutes": self.cadence_minutes,
            "max_interp_steps": self.max_interp_steps,
            "hidden_dim": int(self.models["temperature"].lstm.hidden_size),
        }
        with (directory / "lstm_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        for ch in CHANNELS:
            torch.save(self.models[ch].state_dict(), directory / f"lstm_{ch}.pt")

    @classmethod
    def load(cls, directory: Path) -> "CausalLSTMDetector":
        with (directory / "lstm_meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        hidden_dim = int(meta["hidden_dim"])
        models: dict[Channel, QuantileLSTMNet] = {}
        for ch in CHANNELS:
            net = QuantileLSTMNet(input_dim=9, hidden_dim=hidden_dim)
            state = torch.load(directory / f"lstm_{ch}.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            models[ch] = net
        return cls(
            models=models,
            norm_stats={
                k: {sk: float(sv) for sk, sv in v.items()} for k, v in meta["norm_stats"].items()
            },
            resolutions={k: float(v) for k, v in meta["resolutions"].items()},
            window=int(meta["window"]),
            quantiles=[float(q) for q in meta["quantiles"]],
            cadence_minutes=float(meta["cadence_minutes"]),
            max_interp_steps=int(meta["max_interp_steps"]),
        )

    def _band_score(
        self,
        ch: Channel,
        val: float,
        q05_z: float,
        q50_z: float,
        q95_z: float,
    ) -> tuple[float, float, float, float]:
        mu = self.norm_stats[ch]["mean"]
        sd = self.norm_stats[ch]["std"]
        res = self.resolutions[ch]
        f_low = q05_z * sd + mu
        f_mid = q50_z * sd + mu
        f_high = q95_z * sd + mu
        half_band = max(0.5 * (f_high - f_low), res)
        if val < f_low:
            score = (f_low - val) / half_band
        elif val > f_high:
            score = (val - f_high) / half_band
        else:
            score = 0.0
        return float(score), float(f_low), float(f_mid), float(f_high)

    def score_dataframe(self, df: pd.DataFrame, batch_size: int = 1024) -> pd.DataFrame:
        n = len(df)
        h_sin, h_cos, d_sin, d_cos = _time_enc_arrays(df["ts"])
        z_cols = {
            ch: (
                (df[ch].to_numpy(dtype=np.float32) - self.norm_stats[ch]["mean"])
                / self.norm_stats[ch]["std"]
            )
            for ch in CHANNELS
        }
        raw_cols = {ch: df[ch].to_numpy(dtype=np.float64) for ch in CHANNELS}
        seg_ids = df["segment_id"].to_numpy()
        valid_mask = np.ones(n, dtype=bool)
        for ch in CHANNELS:
            valid_mask &= ~np.isnan(z_cols[ch])

        w = self.window
        valid_indices = [
            idx
            for idx in range(w, n)
            if seg_ids[idx] == seg_ids[idx - w] and valid_mask[idx - w : idx + 1].all()
        ]
        idx_arr = np.asarray(valid_indices, dtype=np.int64)

        out_data: dict[str, np.ndarray] = {}
        for ch in CHANNELS:
            out_data[f"lstm_score_{ch}"] = np.zeros(n, dtype=np.float64)
            out_data[f"lstm_score_withheld_{ch}"] = np.zeros(n, dtype=np.float64)
            out_data[f"lstm_low_{ch}"] = np.full(n, np.nan, dtype=np.float64)
            out_data[f"lstm_mid_{ch}"] = np.full(n, np.nan, dtype=np.float64)
            out_data[f"lstm_high_{ch}"] = np.full(n, np.nan, dtype=np.float64)

        if len(idx_arr) == 0:
            return pd.DataFrame(out_data, index=df.index)

        base = np.column_stack(
            [
                z_cols["temperature"],
                z_cols["pressure"],
                z_cols["humidity"],
                h_sin,
                h_cos,
                d_sin,
                d_cos,
            ]
        ).astype(np.float32)
        ch_to_col = {"temperature": 0, "pressure": 1, "humidity": 2}

        for ch in CHANNELS:
            net = self.models[ch]
            companions = [c for c in CHANNELS if c != ch]
            c_idx = ch_to_col[ch]
            c1_idx = ch_to_col[companions[0]]
            c2_idx = ch_to_col[companions[1]]

            for start in range(0, len(idx_arr), batch_size):
                b_indices = idx_arr[start : start + batch_size]
                m = len(b_indices)
                X_full = np.empty((m, w, 9), dtype=np.float32)
                for row_i, idx in enumerate(b_indices):
                    sl = slice(idx - w, idx)
                    X_full[row_i, :, 0] = base[sl, c_idx]
                    X_full[row_i, :, 1] = base[sl, c1_idx]
                    X_full[row_i, :, 2] = base[sl, c2_idx]
                    X_full[row_i, :, 3] = 1.0
                    X_full[row_i, :, 4] = 1.0
                    X_full[row_i, :, 5:] = base[sl, 3:]

                X_withheld = X_full.copy()
                X_withheld[:, :, 1:5] = 0.0

                with torch.no_grad():
                    q_full = net(torch.from_numpy(X_full)).numpy()
                    q_wh = net(torch.from_numpy(X_withheld)).numpy()

                for row_i, idx in enumerate(b_indices):
                    val = float(raw_cols[ch][idx])
                    sc_f, f_lo, f_mid, f_hi = self._band_score(
                        ch,
                        val,
                        float(q_full[row_i, 0]),
                        float(q_full[row_i, 1]),
                        float(q_full[row_i, 2]),
                    )
                    sc_w, _, _, _ = self._band_score(
                        ch,
                        val,
                        float(q_wh[row_i, 0]),
                        float(q_wh[row_i, 1]),
                        float(q_wh[row_i, 2]),
                    )
                    out_data[f"lstm_score_{ch}"][idx] = sc_f
                    out_data[f"lstm_score_withheld_{ch}"][idx] = sc_w
                    out_data[f"lstm_low_{ch}"][idx] = f_lo
                    out_data[f"lstm_mid_{ch}"][idx] = f_mid
                    out_data[f"lstm_high_{ch}"][idx] = f_hi

        return pd.DataFrame(out_data, index=df.index)

    def update(self, reading: Reading, history: History) -> list[DetectorOutput]:
        if self._prev_ts is not None:
            gap_min = (reading.t - self._prev_ts).total_seconds() / 60.0
            if gap_min > self.cadence_minutes * (self.max_interp_steps + 1) + 1e-6:
                self._buf.clear()
        self._prev_ts = reading.t

        vals = {ch: reading.values.get(ch) for ch in CHANNELS}
        any_missing = any(vals[ch] is None or np.isnan(vals[ch]) for ch in CHANNELS)
        if any_missing or "missing" in reading.flags:
            self._buf.clear()
            return [
                DetectorOutput(channel=ch, score=0.0, reason_code="LSTM_MISSING")
                for ch in CHANNELS
            ]

        outputs: list[DetectorOutput] = []
        if len(self._buf) == self.window:
            win_arr = np.stack(self._buf, axis=0)
            ch_to_col = {"temperature": 0, "pressure": 1, "humidity": 2}
            for ch in CHANNELS:
                companions = [c for c in CHANNELS if c != ch]
                X_full = np.empty((1, self.window, 9), dtype=np.float32)
                X_full[0, :, 0] = win_arr[:, ch_to_col[ch]]
                X_full[0, :, 1] = win_arr[:, ch_to_col[companions[0]]]
                X_full[0, :, 2] = win_arr[:, ch_to_col[companions[1]]]
                X_full[0, :, 3] = 1.0
                X_full[0, :, 4] = 1.0
                X_full[0, :, 5:] = win_arr[:, 3:]

                X_wh = X_full.copy()
                X_wh[0, :, 1:5] = 0.0

                with torch.no_grad():
                    q_full = self.models[ch](torch.from_numpy(X_full)).numpy()[0]
                    q_wh = self.models[ch](torch.from_numpy(X_wh)).numpy()[0]

                val = float(vals[ch])  # type: ignore[arg-type]
                sc_f, f_lo, f_mid, f_hi = self._band_score(
                    ch, val, float(q_full[0]), float(q_full[1]), float(q_full[2])
                )
                sc_wh, _, _, _ = self._band_score(
                    ch, val, float(q_wh[0]), float(q_wh[1]), float(q_wh[2])
                )
                shrinkage = (sc_wh - sc_f) / max(sc_wh, 1e-6) if sc_wh > 0 else 0.0
                outputs.append(
                    DetectorOutput(
                        channel=ch,
                        score=sc_f,
                        reason_code="LSTM_BAND",
                        forecast_low=f_lo,
                        forecast_mid=f_mid,
                        forecast_high=f_hi,
                        metadata={
                            "score_full": sc_f,
                            "score_withheld": sc_wh,
                            "companion_shrinkage": float(shrinkage),
                        },
                    )
                )
        else:
            for ch in CHANNELS:
                outputs.append(DetectorOutput(channel=ch, score=0.0, reason_code="LSTM_WARMUP"))

        hour_frac = reading.t.hour + reading.t.minute / 60.0
        doy = float(reading.t.timetuple().tm_yday)
        h_ang = 2.0 * np.pi * hour_frac / 24.0
        d_ang = 2.0 * np.pi * (doy - 1.0) / 365.25
        step_vec = np.array(
            [
                (float(vals["temperature"]) - self.norm_stats["temperature"]["mean"])
                / self.norm_stats["temperature"]["std"],
                (float(vals["pressure"]) - self.norm_stats["pressure"]["mean"])
                / self.norm_stats["pressure"]["std"],
                (float(vals["humidity"]) - self.norm_stats["humidity"]["mean"])
                / self.norm_stats["humidity"]["std"],
                np.sin(h_ang),
                np.cos(h_ang),
                np.sin(d_ang),
                np.cos(d_ang),
            ],
            dtype=np.float32,
        )
        self._buf.append(step_vec)
        return outputs


def localise_fault_channel(
    full_scores: dict[Channel, float],
    withheld_scores: dict[Channel, float],
    ratio_threshold: float = 1.25,
) -> tuple[Channel | None, dict[str, Any]]:
    ordered = sorted(full_scores.items(), key=lambda x: x[1], reverse=True)
    top_ch, top_score = ordered[0]
    second_ch, second_score = ordered[1]
    shrinkage = (withheld_scores[top_ch] - top_score) / max(withheld_scores[top_ch], 1e-6)
    ratio = top_score / max(second_score, 1e-3)
    localised = top_ch if (top_score > 0.5 and ratio >= ratio_threshold) else None
    return localised, {
        "top_channel": top_ch,
        "top_full_score": float(top_score),
        "second_channel": second_ch,
        "second_full_score": float(second_score),
        "dominance_ratio": float(ratio),
        "top_withheld_score": float(withheld_scores[top_ch]),
        "companion_shrinkage": float(shrinkage),
    }
