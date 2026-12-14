"""Interactive ECG arrhythmia dashboard.

Run from the repository root:
    streamlit run app/dashboard.py

Requires a trained model (python scripts/train_classifier.py) and downloads
MIT-BIH records on first use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ecg_analysis.classification import CLASSES
from ecg_analysis.config import ALL_RECORDS, DS1_TRAIN, DS2_TEST, PACED_RECORDS
from ecg_analysis.data import load_record
from ecg_analysis.pipeline import DEFAULT_MODEL_PATH, ModelBundle, RecordAnalysis, analyze_record

CLASS_INFO = {
    "N": ("Normal", "#257de0"),
    "S": ("Supraventricular ectopic", "#f47230"),
    "V": ("Ventricular ectopic", "#00b894"),
    "F": ("Fusion", "#f2a600"),
}
TRACE_COLOR = "#555555"
NO_MLII = {"102", "104"}


def split_of(record: str) -> str:
    if record in DS1_TRAIN:
        return "DS1 · training"
    if record in DS2_TEST:
        return "DS2 · test"
    return "paced · not used"


@st.cache_resource(show_spinner="Loading model…")
def get_model(path: str) -> ModelBundle:
    return ModelBundle.load(path)


@st.cache_resource(show_spinner="Analysing record…", max_entries=8)
def get_analysis(record: str, beat_source: str, model_path: str) -> RecordAnalysis:
    rec = load_record(record, lead="V5" if record in NO_MLII else "MLII")
    return analyze_record(rec, get_model(model_path), beat_source)  # type: ignore[arg-type]


def ecg_figure(analysis: RecordAnalysis, start_s: float, window_s: float) -> go.Figure:
    rec = analysis.record
    lo = int(start_s * rec.fs)
    hi = min(len(rec.signal), int((start_s + window_s) * rec.fs))
    t = np.arange(lo, hi) / rec.fs
    beats = analysis.beats[(analysis.beats["sample"] >= lo) & (analysis.beats["sample"] < hi)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t,
            y=analysis.clean_signal[lo:hi],
            mode="lines",
            name="ECG",
            line={"color": TRACE_COLOR, "width": 1.2},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    y_beats = analysis.clean_signal[beats["sample"].to_numpy()]
    for cls in CLASSES:
        sel = (beats["predicted"] == cls).to_numpy()
        if not sel.any():
            continue
        b = beats[sel]
        reference = b["true_label"].fillna("none (unmatched detection)")
        fig.add_trace(
            go.Scatter(
                x=b["time_s"],
                y=y_beats[sel],
                mode="markers",
                name=f"{cls} · {CLASS_INFO[cls][0]}",
                marker={
                    "color": CLASS_INFO[cls][1],
                    "size": 10,
                    "line": {"color": "white", "width": 2},
                },
                customdata=np.column_stack([b["confidence"] * 100, reference, b["heart_rate_bpm"]]),
                hovertemplate=(
                    "<b>Predicted %{fullData.name}</b><br>t = %{x:.2f} s<br>"
                    "Confidence %{customdata[0]:.0f}%<br>Reference: %{customdata[1]}<br>"
                    "Heart rate %{customdata[2]:.0f} bpm<extra></extra>"
                ),
            )
        )
    in_view = (analysis.missed_samples >= lo) & (analysis.missed_samples < hi)
    missed = analysis.missed_samples[in_view]
    if len(missed):
        fig.add_trace(
            go.Scatter(
                x=missed / rec.fs,
                y=analysis.clean_signal[missed],
                mode="markers",
                name="Missed by detector",
                marker={
                    "symbol": "diamond-open",
                    "size": 14,
                    "color": "#333333",
                    "line": {"width": 2},
                },
                hovertemplate="<b>Reference beat missed by the detector</b><br>"
                "t = %{x:.2f} s<extra></extra>",
            )
        )
    wrong = beats["true_label"].isin(CLASSES) & (beats["true_label"] != beats["predicted"])
    if wrong.any():
        fig.add_trace(
            go.Scatter(
                x=beats.loc[wrong, "time_s"],
                y=y_beats[wrong.to_numpy()],
                mode="markers",
                name="Disagrees with reference",
                marker={
                    "symbol": "circle-open",
                    "size": 20,
                    "color": "#c8312f",
                    "line": {"width": 2},
                },
                hoverinfo="skip",
            )
        )
    fig.update_layout(
        height=360,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis_title="Time (s)",
        yaxis_title=f"{rec.lead} ({rec.metadata.get('units', 'mV')})",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hovermode="closest",
    )
    fig.update_xaxes(
        range=[start_s, start_s + window_s], showgrid=True, gridcolor="rgba(128,128,128,0.15)"
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


def heart_rate_figure(analysis: RecordAnalysis, start_s: float, window_s: float) -> go.Figure:
    beats = analysis.beats
    minutes = beats["time_s"] / 60
    # Rolling median over 9 beats: shows the trend without single ectopic spikes.
    trend = beats["heart_rate_bpm"].rolling(9, center=True, min_periods=1).median()
    fig = go.Figure(
        go.Scatter(
            x=minutes,
            y=trend,
            mode="lines",
            line={"color": "#257de0", "width": 2},
            hovertemplate="%{x:.1f} min: %{y:.0f} bpm<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_vrect(
        x0=start_s / 60,
        x1=(start_s + window_s) / 60,
        fillcolor="rgba(128,128,128,0.25)",
        line_width=0,
        annotation_text="view",
        annotation_position="top left",
    )
    fig.update_layout(
        height=220,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis_title="Time (min)",
        yaxis_title="Heart rate (bpm)",
        hovermode="x",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    return fig


def jump_targets(analysis: RecordAnalysis, cls: str, after_s: float) -> float | None:
    times = analysis.beats.loc[analysis.beats["predicted"] == cls, "time_s"].to_numpy()
    later = times[times > after_s + 0.5]
    return float(later[0]) if len(later) else (float(times[0]) if len(times) else None)


def main() -> None:
    st.set_page_config(page_title="ECG Arrhythmia Analysis", layout="wide")

    with st.sidebar:
        st.header("Record")
        record = st.selectbox(
            "MIT-BIH record",
            ALL_RECORDS,
            index=ALL_RECORDS.index("233"),
            format_func=lambda r: f"{r}  ·  {split_of(r)}",
        )
        source_label = st.radio(
            "Beats to classify",
            ["Detected (Pan-Tompkins)", "Annotated (reference positions)"],
            help="Detected beats show the full automatic pipeline. Annotated positions match the "
            "published evaluation protocol.",
        )
        beat_source = "detected" if source_label.startswith("Detected") else "annotated"
        window_s = st.select_slider("Window (s)", options=[5, 10, 20, 30, 60], value=10)
        model_path = st.text_input("Model file", str(DEFAULT_MODEL_PATH))

    if not Path(model_path).exists():
        st.error(
            f"Model file `{model_path}` not found. Train it first:\n\n"
            "```bash\npython scripts/build_features.py\npython scripts/train_classifier.py\n```"
        )
        st.stop()

    analysis = get_analysis(record, beat_source, model_path)
    rec = analysis.record
    duration = rec.duration_s

    st.title(f"Record {rec.name}")
    st.caption(f"Lead {rec.lead} · {duration / 60:.1f} min · {rec.fs:.0f} Hz · {split_of(record)}")
    if record in DS1_TRAIN:
        st.warning(
            "This patient is in the **training set (DS1)**: the classifier has seen these beats, "
            "so agreement here is optimistic. Pick a DS2 record to see performance on an unseen "
            "patient."
        )
    elif record in PACED_RECORDS:
        st.warning(
            "Paced record: excluded from training and testing. Paced beats (AAMI class Q) are not "
            "modelled, so they are forced into N, S, V or F."
        )

    # Headline numbers.
    counts = analysis.predicted_counts()
    report = analysis.classification_report()
    cols = st.columns(5)
    cols[0].metric("Beats analysed", f"{len(analysis.beats):,}")
    cols[1].metric("Median heart rate", f"{analysis.beats['heart_rate_bpm'].median():.0f} bpm")
    cols[2].metric(
        "Abnormal beats (S, V, F)",
        f"{counts['S'] + counts['V'] + counts['F']:,}",
        help=" · ".join(f"{c}: {n:,}" for c, n in counts.items()),
        delta_color="off",
    )
    if analysis.detection is not None:
        det = analysis.detection
        cols[3].metric(
            "Detection Se / +P (%)",
            f"{100 * det.sensitivity:.1f} / {100 * det.positive_predictivity:.1f}",
            help="Against the reference annotations, 150 ms tolerance (AAMI EC57).",
        )
    else:
        cols[3].metric("Beat detection", "reference positions")
    if report is not None:
        cols[4].metric(
            "Label agreement",
            f"{100 * report.accuracy:.1f}%",
            help="Share of beats whose predicted class matches the cardiologists' AAMI class.",
        )

    # Navigation.
    st.subheader("ECG")
    max_start = max(0.0, duration - window_s)
    if "start_s" not in st.session_state or st.session_state.get("record") != record:
        st.session_state.start_s = 0.0
        st.session_state.record = record
    nav = st.columns([3, 1, 1, 1])
    for col, cls in zip(nav[1:], ("S", "V", "F"), strict=True):
        if col.button(f"Next {cls} beat", disabled=counts[cls] == 0, use_container_width=True):
            target = jump_targets(analysis, cls, st.session_state.start_s + window_s / 2)
            if target is not None:
                st.session_state.start_s = float(np.clip(target - window_s / 2, 0, max_start))
    start_s = nav[0].slider(
        "Window start (s)",
        0.0,
        float(max_start),
        key="start_s",
        step=1.0,
        label_visibility="collapsed",
    )

    st.plotly_chart(ecg_figure(analysis, start_s, window_s), use_container_width=True)
    st.plotly_chart(heart_rate_figure(analysis, start_s, window_s), use_container_width=True)

    # Per-record evaluation.
    if report is not None:
        st.subheader("Classification against reference labels (this record)")
        left, right = st.columns(2)
        per_class = report.per_class()
        per_class = per_class[per_class["beats"] > 0]
        left.dataframe(
            (per_class[["beats", "sensitivity", "positive_predictivity"]] * [1, 100, 100])
            .rename(columns={"sensitivity": "Se (%)", "positive_predictivity": "+P (%)"})
            .style.format({"beats": "{:,.0f}", "Se (%)": "{:.1f}", "+P (%)": "{:.1f}"}, na_rep="–"),
            use_container_width=True,
        )
        right.dataframe(
            report.confusion_frame().rename_axis(index="true \\ predicted"),
            use_container_width=True,
        )

    with st.expander("Beats in view"):
        lo, hi = start_s, start_s + window_s
        view = analysis.beats[(analysis.beats["time_s"] >= lo) & (analysis.beats["time_s"] < hi)]
        st.dataframe(
            view[["time_s", "predicted", "confidence", "true_label", "heart_rate_bpm"]]
            .rename(
                columns={
                    "time_s": "time (s)",
                    "true_label": "reference",
                    "heart_rate_bpm": "HR (bpm)",
                }
            )
            .style.format(
                {"time (s)": "{:.2f}", "confidence": "{:.0%}", "HR (bpm)": "{:.0f}"}, na_rep="–"
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "Research prototype trained on the MIT-BIH Arrhythmia Database. Not a medical device and "
        "not for clinical use."
    )


main()
