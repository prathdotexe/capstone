"""SkyGuard AI — Replay-driven causal monitoring & honest evaluation dashboard (Spec Section 20)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from skyguard.config import project_root
from skyguard.explain.explainer import explain, format_explanation_text
from skyguard.replay.engine import (
    SCENARIO_PRESETS,
    LiveSkyGuardEngine,
    load_scenario_dataframe,
    load_scenario_lstm_map,
    replay,
)
from skyguard.types import CHANNELS, Reading

st.set_page_config(page_title="SkyGuard AI — Weather Station Anomaly Monitor", layout="wide")


@st.cache_data(show_spinner=False)
def _load_eval_results(root_str: str) -> dict[str, Any] | None:
    p = Path(root_str) / "reports" / "results.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _load_scenario_df(preset_name: str, root_str: str) -> pd.DataFrame:
    return load_scenario_dataframe(preset_name, Path(root_str))


@st.cache_data(show_spinner=False)
def _load_scenario_lstm(preset_name: str, root_str: str) -> dict[str, Any]:
    return load_scenario_lstm_map(preset_name, Path(root_str))


def _ensure_state(root: Path, preset_name: str, mode: str, budget: float) -> None:
    if (
        "engine" not in st.session_state
        or st.session_state.get("active_preset") != preset_name
        or st.session_state.get("active_mode") != mode
        or st.session_state.get("active_budget") != budget
    ):
        df = _load_scenario_df(preset_name, str(root))
        lstm_map = _load_scenario_lstm(preset_name, str(root))
        readings = list(replay(df, speed=1.0, realtime_sleep=False))
        eng = LiveSkyGuardEngine(root=root, mode=mode, budget_per_1000h=budget)
        # Warm up first 36 steps (6 hours) so charts are immediately populated
        warmup = min(36, len(readings))
        for i in range(warmup):
            eng.step(readings[i], precomputed_lstm=lstm_map.get(readings[i].t.isoformat()))
        st.session_state["engine"] = eng
        st.session_state["readings"] = readings
        st.session_state["lstm_map"] = lstm_map
        st.session_state["cursor"] = warmup
        st.session_state["active_preset"] = preset_name
        st.session_state["active_mode"] = mode
        st.session_state["active_budget"] = budget


def _render_channel_figure(eng: LiveSkyGuardEngine) -> go.Figure:
    recs = eng.records[-360:]  # last 60 hours window
    ts = [r.t for r in recs]

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.26, 0.26, 0.26, 0.22],
        subplot_titles=(
            "Temperature (°C) & Causal Band",
            "Pressure (mbar) & Causal Band",
            "Relative Humidity (%) & Causal Band",
            "Max Anomaly Score (ECDF Quantile vs. Budget Threshold)",
        ),
    )

    colors = {"temperature": "#d97706", "pressure": "#0284c7", "humidity": "#0f766e"}
    for row_idx, ch in enumerate(CHANNELS, start=1):
        obs = [r.values[ch] for r in recs]
        hi = [r.forecast_high[ch] for r in recs]
        lo = [r.forecast_low[ch] for r in recs]

        fig.add_trace(
            go.Scatter(
                x=ts,
                y=hi,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row_idx,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=lo,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(148, 163, 184, 0.22)",
                name=f"{ch} forecast band",
                showlegend=False,
            ),
            row=row_idx,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=obs,
                mode="lines",
                line={"color": colors[ch], "width": 1.8},
                name=ch.title(),
                showlegend=False,
            ),
            row=row_idx,
            col=1,
        )

    # Overlay incident markers
    ts_set = {t for t in ts}
    rec_by_t = {r.t: r for r in recs}
    ch_to_row = {"temperature": 1, "pressure": 2, "humidity": 3}
    marker_styles = {
        "OPEN_PROVISIONAL": ("diamond", "#f59e0b", "Provisional"),
        "CONFIRMED_FAULT": ("x", "#dc2626", "Confirmed Fault"),
        "RECLASSIFIED_WEATHER": ("circle", "#0d9488", "Reclassified Weather"),
    }
    for st_name, (sym, col, lbl) in marker_styles.items():
        pts_x: dict[str, list[str]] = {ch: [] for ch in CHANNELS}
        pts_y: dict[str, list[float]] = {ch: [] for ch in CHANNELS}
        for inc in eng.get_incidents():
            for rev in inc.revisions:
                iso = rev.t.isoformat()
                if rev.to_state == st_name and iso in ts_set:
                    yval = rec_by_t[iso].values.get(inc.channel)
                    if yval is not None:
                        pts_x[inc.channel].append(iso)
                        pts_y[inc.channel].append(float(yval))
        for ch in CHANNELS:
            if pts_x[ch]:
                fig.add_trace(
                    go.Scatter(
                        x=pts_x[ch],
                        y=pts_y[ch],
                        mode="markers",
                        marker={"symbol": sym, "size": 10, "color": col},
                        name=f"{lbl} ({ch})",
                    ),
                    row=ch_to_row[ch],
                    col=1,
                )

    max_anom = [max(r.anomaly_score.values()) for r in recs]
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=max_anom,
            mode="lines",
            line={"color": "#475569", "width": 1.6},
            name="Max anomaly score",
        ),
        row=4,
        col=1,
    )
    fig.add_hline(
        y=eng._threshold,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Budget threshold ({eng._threshold:.5f})",
        row=4,
        col=1,
    )

    fig.update_layout(
        height=760,
        margin={"l": 50, "r": 20, "t": 35, "b": 25},
        template="plotly_white",
        legend={"orientation": "h", "y": -0.05},
    )
    return fig


def main() -> None:
    root = project_root()
    st.title("SkyGuard AI — Causal Weather Station Anomaly Monitor")
    st.caption(
        "Real-time causal anomaly detection across temperature, pressure & humidity on Jena Climate (2009–2016)"
    )

    with st.sidebar:
        st.header("Replay Controls")
        preset_name = st.selectbox("Scenario", list(SCENARIO_PRESETS.keys()))
        st.caption(SCENARIO_PRESETS[preset_name]["description"])
        mode_label = st.radio("System Mode", ["Full system (+ ML)", "Rules only"], index=0)
        mode = "full_system" if "Full" in mode_label else "rules_only"
        budget = st.select_slider(
            "False-alert budget (per 1,000h)", options=[0.25, 0.5, 1.0], value=0.5
        )
        step_size = st.slider("Steps per advance (10-min intervals)", 1, 72, 18)

        _ensure_state(root, preset_name, mode, float(budget))
        eng: LiveSkyGuardEngine = st.session_state["engine"]
        readings: list[Reading] = st.session_state["readings"]
        lstm_map: dict[str, Any] = st.session_state.get("lstm_map", {})
        cursor: int = st.session_state["cursor"]

        col_a, col_b, col_c = st.columns(3)
        if col_a.button("Step", use_container_width=True):
            end_i = min(cursor + step_size, len(readings))
            for i in range(cursor, end_i):
                eng.step(readings[i], precomputed_lstm=lstm_map.get(readings[i].t.isoformat()))
            st.session_state["cursor"] = end_i
            cursor = end_i
        if col_b.button("Finish", use_container_width=True):
            for i in range(cursor, len(readings)):
                eng.step(readings[i], precomputed_lstm=lstm_map.get(readings[i].t.isoformat()))
            st.session_state["cursor"] = len(readings)
            cursor = len(readings)
        if col_c.button("Reset", use_container_width=True):
            del st.session_state["engine"]
            st.rerun()

        st.divider()
        st.subheader("Inject Live Test Fault")
        inj_ch = st.selectbox("Channel", list(CHANNELS))
        c1, c2, c3 = st.columns(3)
        if c1.button("Spike", use_container_width=True):
            mag = {"temperature": 8.0, "pressure": 12.0, "humidity": 30.0}[inj_ch]
            eng.schedule_spike(inj_ch, magnitude=mag, steps=3)
        if c2.button("Freeze", use_container_width=True):
            eng.schedule_freeze(inj_ch, steps=18)
        if c3.button("Drift", use_container_width=True):
            rate = {"temperature": 0.25, "pressure": 0.4, "humidity": 1.2}[inj_ch]
            eng.schedule_drift(inj_ch, rate_per_step=rate, steps=36)

    tab_live, tab_eval = st.tabs(["Live Causal Replay", "Honest Evaluation & Ablations"])

    with tab_live:
        eng = st.session_state["engine"]
        readings = st.session_state["readings"]
        cursor = st.session_state["cursor"]
        last_rec = eng.records[-1] if eng.records else None
        incidents = eng.get_incidents()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Replay Progress", f"{cursor} / {len(readings)} steps")
        k2.metric("Current Timestamp", last_rec.t[:19].replace("T", " ") if last_rec else "—")
        k3.metric("Total Incidents", len(incidents))
        confirmed_n = sum(
            1 for inc in incidents if any(r.to_state == "CONFIRMED_FAULT" for r in inc.revisions)
        )
        k4.metric("Confirmed Faults", confirmed_n)

        if eng.records:
            st.plotly_chart(_render_channel_figure(eng), use_container_width=True)

        st.subheader("Incident Feed & Causal Revision Inspector")
        if not incidents:
            st.info("No incidents opened in the replayed stretch so far.")
        else:
            inc_rows = [
                {
                    "ID": inc.id,
                    "Opened": inc.opened_at.strftime("%Y-%m-%d %H:%M"),
                    "Channel": inc.channel,
                    "Kind": inc.kind,
                    "State": inc.state,
                    "Anomaly Score": round(inc.anomaly_score, 5),
                    "Fault Confidence": round(inc.fault_confidence, 3),
                    "Severity": inc.severity,
                    "Duration (min)": inc.duration_reports * 10,
                }
                for inc in reversed(incidents)
            ]
            st.dataframe(pd.DataFrame(inc_rows), use_container_width=True, hide_index=True)

            sel_id = st.selectbox("Inspect Incident", [inc.id for inc in reversed(incidents)])
            sel_inc = next(inc for inc in incidents if inc.id == sel_id)
            expl = explain(sel_inc)
            st.code(format_explanation_text(expl), language="text")

    with tab_eval:
        results = _load_eval_results(str(root))
        if results is None:
            st.warning("reports/results.json not found. Run scripts/run_eval.py first.")
        else:
            brier = results["confidence_calibration_test"]["brier_score"]
            st.metric("Test Split Confidence Brier Score", f"{brier:.4f}")
            ab_df = pd.DataFrame(
                [
                    {
                        "System / Ablation": m["label"],
                        "Event Recall (%)": round(m["event_recall"] * 100.0, 1),
                        "Median Delay (min)": m["median_delay_minutes"],
                        "Localisation (%)": round(m["localisation_accuracy"] * 100.0, 1),
                        "Control Retention (%)": round(m["control_retention"] * 100.0, 1),
                        "Test Clean Confirmed FA/1000h": round(m["test_clean_rate_confirmed_per_1000h"], 2),
                        "Point PR-AUC (Ref)": round(m["point_pr_auc_reference_only"] or 0.0, 3),
                    }
                    for m in results["ablations_at_headline_budget"].values()
                ]
            )
            st.dataframe(ab_df, use_container_width=True, hide_index=True)

            fig_dir = root / "reports" / "figures"
            c1, c2 = st.columns(2)
            for idx, fname in enumerate(
                [
                    "fig1_budget_recall.png",
                    "fig2_fault_type_recall.png",
                    "fig3_ablation_summary.png",
                    "fig4_reliability_curve.png",
                ]
            ):
                p = fig_dir / fname
                if p.exists():
                    (c1 if idx % 2 == 0 else c2).image(str(p), use_container_width=True)


if __name__ == "__main__":
    main()
