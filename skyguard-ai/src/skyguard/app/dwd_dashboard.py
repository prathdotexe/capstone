"""Local Streamlit dashboard for the independent DWD three-station pilot."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data/processed/dwd/dwd_pilot_anomaly_results.parquet"
QUALITY_PATH = ROOT / "reports/data_quality/dwd_pilot_data_quality.csv"
EVENTS_PATH = ROOT / "reports/modeling/dwd/priority_event_validation/pattern_analysis/event_pattern_summary.csv"

st.set_page_config(page_title="SkyGuard AI — DWD Pilot", layout="wide")
st.title("SkyGuard AI — DWD Pilot Monitor")
st.caption(
    "Independent DWD 10-minute station pilot · 2020–2025 · "
    "Unsupervised anomaly candidates are not confirmed faults."
)


@st.cache_data(show_spinner="Loading DWD pilot observations…")
def load_observations(path: str, modified: float) -> pd.DataFrame:
    del modified
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["station_id"] = frame["station_id"].astype(str).str.zfill(5)
    return frame


@st.cache_data(show_spinner=False)
def load_csv(path: str, modified: float) -> pd.DataFrame:
    del modified
    return pd.read_csv(path)


if not DATA_PATH.is_file():
    st.warning("DWD model output is not available yet.")
    st.code(
        "python skyguard-ai/scripts/parse_dwd_pilot_data.py\n"
        "python skyguard-ai/scripts/train_dwd_baseline.py\n"
        "python skyguard-ai/scripts/analyze_dwd_priority_events.py"
    )
    st.stop()

data = load_observations(str(DATA_PATH), DATA_PATH.stat().st_mtime)
stations = sorted(data["station_id"].dropna().unique().tolist())
station_names = (
    data[["station_id", "station_name"]].drop_duplicates().set_index("station_id")["station_name"].to_dict()
    if "station_name" in data.columns else {}
)

with st.sidebar:
    st.header("Filters")
    station_id = st.selectbox(
        "Station",
        stations,
        format_func=lambda value: f"{value} — {station_names.get(value, value)}",
    )
    station_data = data.loc[data["station_id"] == station_id].copy()
    minimum = station_data["timestamp"].min().date()
    maximum = station_data["timestamp"].max().date()
    date_range = st.date_input("Date range", value=(minimum, maximum), min_value=minimum, max_value=maximum)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range
filtered = station_data.loc[
    station_data["timestamp"].dt.date.between(start_date, end_date)
].copy()

test_rows = filtered.loc[filtered["model_split"] == "test"]
candidate_count = int(test_rows["is_anomaly_candidate"].sum())
candidate_pct = float(test_rows["is_anomaly_candidate"].mean() * 100) if len(test_rows) else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Observations in view", f"{len(filtered):,}")
m2.metric("Test anomaly candidates", f"{candidate_count:,}")
m3.metric("Candidate rate in test view", f"{candidate_pct:.2f}%")
m4.metric("Channels used", "Temperature · Humidity")

st.subheader(f"{station_id} — {station_names.get(station_id, 'DWD station')}")
plot_data = filtered.sort_values("timestamp")
if len(plot_data) > 6000:
    stride = max(1, len(plot_data) // 6000)
    plot_data = plot_data.iloc[::stride].copy()
anomalies = filtered.loc[
    filtered["is_anomaly_candidate"] & filtered["model_split"].eq("test")
]

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=plot_data["timestamp"], y=plot_data["temperature_c"],
    mode="lines", name="Air temperature (°C)", yaxis="y",
))
fig.add_trace(go.Scatter(
    x=plot_data["timestamp"], y=plot_data["humidity_pct"],
    mode="lines", name="Relative humidity (%)", yaxis="y2",
))
fig.add_trace(go.Scatter(
    x=anomalies["timestamp"], y=anomalies["temperature_c"],
    mode="markers", name="Anomaly candidates (test)",
    marker={"symbol": "x", "size": 7},
    yaxis="y",
))
fig.update_layout(
    height=520,
    template="plotly_white",
    hovermode="x unified",
    xaxis_title="DWD timestamp (source time; no timezone conversion applied)",
    yaxis={"title": "Temperature (°C)"},
    yaxis2={"title": "Relative humidity (%)", "overlaying": "y", "side": "right", "range": [0, 105]},
    legend={"orientation": "h", "y": 1.12},
    margin={"l": 50, "r": 55, "t": 60, "b": 45},
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Recent candidate observations")
    display_cols = [
        "timestamp", "temperature_c", "humidity_pct", "anomaly_score",
        "model_split", "source_qn",
    ]
    display_cols = [column for column in display_cols if column in anomalies.columns]
    st.dataframe(
        anomalies.sort_values("anomaly_score", ascending=False)[display_cols].head(100),
        use_container_width=True,
        hide_index=True,
    )
with right:
    st.subheader("Data quality audit")
    if QUALITY_PATH.is_file():
        quality = load_csv(str(QUALITY_PATH), QUALITY_PATH.stat().st_mtime)
        st.dataframe(
            quality.loc[quality["station_id"].astype(str).str.zfill(5) == station_id],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run the DWD parser to generate the quality audit.")

st.subheader("Priority-window cross-station analysis")
if EVENTS_PATH.is_file():
    events = load_csv(str(EVENTS_PATH), EVENTS_PATH.stat().st_mtime)
    st.dataframe(events, use_container_width=True, hide_index=True)
else:
    st.info("Run scripts/analyze_dwd_priority_events.py to generate this report.")

st.caption(
    "Interpretation: Isolation Forest candidates are unusual observations under the fitted "
    "per-station baseline. They may reflect weather, sensor behaviour, missingness or data "
    "artefacts. Cross-station agreement is descriptive and does not establish a physical cause. "
    "Pressure is excluded because the selected DWD pilot archives contained no usable pressure values."
)
