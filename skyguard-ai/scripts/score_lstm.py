"""Isolated PyTorch LSTM batch scorer (avoids mixing OpenMP runtimes with scikit-learn)."""

from __future__ import annotations

import pandas as pd
import torch
from loguru import logger

from skyguard.config import load_configs, project_root
from skyguard.detectors.lstm import CausalLSTMDetector
from skyguard.eval.injection import apply_injection_plan, load_injection_plan


def _score_with_patch(
    df_faulted: pd.DataFrame,
    clean_lstm_df: pd.DataFrame,
    events: list[dict],
    lstm_det: CausalLSTMDetector,
) -> pd.DataFrame:
    out = clean_lstm_df.copy()
    n = len(df_faulted)
    w = lstm_det.window
    merged_spans: list[tuple[int, int]] = []
    for ev in events:
        s = max(0, int(ev["start_idx"]) - w - 2)
        e = min(n, int(ev["end_idx"]) + 24)
        if merged_spans and s <= merged_spans[-1][1]:
            merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e))
        else:
            merged_spans.append((s, e))

    for s, e in merged_spans:
        sub = df_faulted.iloc[s:e].reset_index(drop=True)
        sub_scores = lstm_det.score_dataframe(sub)
        valid_start = min(w, len(sub))
        if valid_start < len(sub):
            for col in out.columns:
                out.iloc[s + valid_start : e, out.columns.get_loc(col)] = sub_scores[col].iloc[
                    valid_start:
                ].to_numpy()
    return out


def main() -> None:
    torch.set_num_threads(2)
    root = project_root()
    default_cfg, channels_cfg = load_configs()
    proc = root / "data" / "processed"

    df_clean = pd.read_parquet(proc / "jena_clean.parquet")
    lstm_det = CausalLSTMDetector.load(root / "models" / "lstm")

    seed = int(default_cfg["injection"]["seed"])
    val_plan = load_injection_plan(root / "data" / "injections" / f"validation_{seed}.json")
    test_plan = load_injection_plan(root / "data" / "injections" / f"test_{seed}.json")

    train_fit_mask = (
        (df_clean["split"] == "train")
        & (df_clean["ts"].dt.year == int(default_cfg["splits"]["fault_free_fit_year"]))
        & (~df_clean["exclude_from_fit"])
    ).to_numpy()
    df_fit_yr = df_clean.loc[train_fit_mask].reset_index(drop=True)
    df_val = df_clean.loc[df_clean["split"] == "validation"].reset_index(drop=True)
    df_test = df_clean.loc[df_clean["split"] == "test"].reset_index(drop=True)

    logger.info("Scoring LSTM on fit year ({} rows)...", len(df_fit_yr))
    lstm_det.score_dataframe(df_fit_yr).to_parquet(proc / "lstm_scores_fit.parquet", index=False)

    logger.info("Scoring LSTM on validation clean & faulted ({} rows)...", len(df_val))
    val_clean_sc = lstm_det.score_dataframe(df_val)
    val_clean_sc.to_parquet(proc / "lstm_scores_val_clean.parquet", index=False)
    df_val_faulted = apply_injection_plan(df_val, val_plan, channels_cfg)
    _score_with_patch(df_val_faulted, val_clean_sc, val_plan["events"], lstm_det).to_parquet(
        proc / "lstm_scores_val_fault.parquet", index=False
    )

    logger.info("Scoring LSTM on test clean & faulted ({} rows)...", len(df_test))
    test_clean_sc = lstm_det.score_dataframe(df_test)
    test_clean_sc.to_parquet(proc / "lstm_scores_test_clean.parquet", index=False)
    df_test_faulted = apply_injection_plan(df_test, test_plan, channels_cfg)
    _score_with_patch(df_test_faulted, test_clean_sc, test_plan["events"], lstm_det).to_parquet(
        proc / "lstm_scores_test_fault.parquet", index=False
    )

    tz = df_clean["ts"].dt.tz
    nat_wins = [
        ("nat_0", "2011-06-05 12:00:00", "2011-06-07 12:00:00"),
        ("nat_1", "2013-11-21 12:00:00", "2013-11-25 00:00:00"),
        ("nat_2", "2015-07-04 00:00:00", "2015-07-06 23:50:00"),
    ]
    for tag, ws_str, we_str in nat_wins:
        ws = pd.Timestamp(ws_str).tz_localize(tz)
        we = pd.Timestamp(we_str).tz_localize(tz)
        sub = df_clean[(df_clean["ts"] >= ws) & (df_clean["ts"] <= we)].reset_index(drop=True)
        lstm_det.score_dataframe(sub).to_parquet(proc / f"lstm_scores_{tag}.parquet", index=False)

    logger.info("Saved all cached LSTM score parquets cleanly.")


if __name__ == "__main__":
    main()
