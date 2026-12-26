import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from .detection import DetectionResult


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top left, rgba(0, 229, 255, 0.12), transparent 32%),
                        radial-gradient(circle at bottom right, rgba(255, 45, 85, 0.10), transparent 30%),
                        #07111f;
            color: #e8f6ff;
        }
        .dg-card {
            border: 1px solid rgba(0, 229, 255, 0.22);
            border-radius: 16px;
            padding: 18px;
            background: rgba(8, 18, 32, 0.78);
            box-shadow: 0 0 28px rgba(0, 229, 255, 0.10);
        }
        .dg-badge {
            display: inline-block;
            padding: 7px 14px;
            border-radius: 999px;
            font-weight: 800;
            letter-spacing: 0.08em;
        }
        .dg-real {
            background: rgba(0, 255, 170, 0.12);
            color: #00ffb0;
            border: 1px solid rgba(0, 255, 170, 0.45);
        }
        .dg-fake {
            background: rgba(255, 45, 85, 0.12);
            color: #ff5c7a;
            border: 1px solid rgba(255, 45, 85, 0.5);
        }
        .dg-demo {
            background: rgba(255, 190, 0, 0.12);
            color: #ffd166;
            border: 1px solid rgba(255, 190, 0, 0.45);
        }
        .dg-inconclusive {
            background: rgba(120, 120, 255, 0.12);
            color: #aab4ff;
            border: 1px solid rgba(120, 120, 255, 0.45);
        }
        .dg-info {
            border-left: 4px solid #00e5ff;
            background: rgba(0, 229, 255, 0.08);
            padding: 12px 16px;
            border-radius: 8px;
            margin: 12px 0;
        }
        .dg-warning {
            border-left: 4px solid #ffd166;
            background: rgba(255, 190, 0, 0.08);
            padding: 12px 16px;
            border-radius: 8px;
            margin: 12px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def verdict_badge(result: DetectionResult) -> str:
    verdict = result.verdict.upper()
    if verdict in {"FAKE", "POTENTIALLY FAKE"}:
        verdict_class = "dg-fake"
    elif verdict == "REAL":
        verdict_class = "dg-real"
    else:
        verdict_class = "dg-inconclusive"

    badges = [f'<span class="dg-badge {verdict_class}">{result.verdict}</span>']
    if result.is_demonstration:
        badges.append('<span class="dg-badge dg-demo">DEMONSTRATION ONLY</span>')
    return " ".join(badges)


def render_probability_chart(result: DetectionResult) -> None:
    if not result.frame_scores:
        return

    timestamps = [score.timestamp_seconds for score in result.frame_scores]
    fake_values = [score.fake_probability * 100.0 for score in result.frame_scores]
    full_values = [
        score.full_frame_fake_probability * 100.0 if score.full_frame_fake_probability is not None else np.nan
        for score in result.frame_scores
    ]
    suspicious_flags = [score.suspicious for score in result.frame_scores]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(
        timestamps,
        fake_values,
        color="#00e5ff",
        linewidth=2.2,
        marker="o",
        markersize=5,
        label="Primary prediction",
    )
    if any(not np.isnan(value) for value in full_values):
        ax.plot(
            timestamps,
            full_values,
            color="#ffd166",
            linewidth=1.6,
            linestyle="--",
            marker="s",
            markersize=4,
            label="Full-frame context",
        )

    if result.fake_threshold or result.real_threshold:
        ax.axhspan(
            result.real_threshold * 100.0,
            result.fake_threshold * 100.0,
            color="#aab4ff",
            alpha=0.10,
            label="Inconclusive band",
        )
        ax.axhline(
            result.fake_threshold * 100.0,
            color="#ff5c7a",
            linewidth=1.4,
            linestyle="--",
            label=f"FAKE >= {result.fake_threshold * 100.0:.0f}%",
        )
        ax.axhline(
            result.real_threshold * 100.0,
            color="#00ffb0",
            linewidth=1.4,
            linestyle="--",
            label=f"REAL <= {result.real_threshold * 100.0:.0f}%",
        )

    for x_value, y_value, is_suspicious in zip(timestamps, fake_values, suspicious_flags):
        if is_suspicious:
            ax.scatter(
                [x_value],
                [y_value],
                marker="X",
                s=140,
                color="#ff5c7a",
                edgecolors="white",
                linewidths=1.2,
                zorder=6,
            )

    ax.set_title("Frame-level fake probability", color="#e8f6ff")
    ax.set_xlabel("Timestamp (s)", color="#e8f6ff")
    ax.set_ylabel("Fake probability (%)", color="#e8f6ff")
    ax.set_ylim(0, 100)
    ax.grid(color="#22364d", alpha=0.6)
    ax.tick_params(colors="#cfe8ff")
    for spine in ax.spines.values():
        spine.set_color("#2b4a6f")
    ax.legend(loc="best", fontsize=8, facecolor="#0b1626", edgecolor="#2b4a6f", labelcolor="#e8f6ff")
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    st.image(buffer, use_container_width=True)


def render_result(result: DetectionResult) -> None:
    st.markdown('<div class="dg-card">', unsafe_allow_html=True)
    st.markdown(verdict_badge(result), unsafe_allow_html=True)

    if result.is_demonstration:
        st.markdown(
            '<div class="dg-warning"><strong>Demonstration result.</strong> '
            "The active detector is a deterministic placeholder heuristic, not a trained deepfake model. "
            "It cannot verify authenticity.</div>",
            unsafe_allow_html=True,
        )
    elif result.disclaimer:
        st.markdown(
            f'<div class="dg-info"><strong>Model prediction.</strong> {result.disclaimer}</div>',
            unsafe_allow_html=True,
        )

    top_columns = st.columns(4)
    top_columns[0].metric("Confidence", f"{result.confidence:.1f}%")
    top_columns[1].metric("Fake probability", f"{result.fake_probability * 100.0:.1f}%")
    top_columns[2].metric("Real probability", f"{result.real_probability * 100.0:.1f}%")
    top_columns[3].metric("Risk score", f"{result.risk_score:.1f}/100")

    detail_columns = st.columns(4)
    detail_columns[0].metric("Frames analyzed", result.frames_analyzed)
    detail_columns[1].metric("Faces detected", result.faces_detected)
    detail_columns[2].metric("Suspicious frames", result.suspicious_frames)
    detail_columns[3].metric("Inconclusive frames", result.inconclusive_frames)

    st.caption(
        f"Model: {result.model_name} | Backend: {result.model_backend or ('demo' if result.is_demonstration else 'model')} | "
        f"Aggregation: {result.aggregation_method or 'n/a'}"
    )
    st.progress(min(1.0, max(0.0, result.confidence / 100.0)), text=f"Confidence {result.confidence:.1f}%")

    if result.fake_probability or result.real_probability:
        probability_df = pd.DataFrame(
            {
                "Probability": [
                    result.fake_probability * 100.0,
                    result.real_probability * 100.0,
                ]
            },
            index=["Fake", "Real"],
        )
        st.bar_chart(probability_df)

    if result.fake_threshold or result.real_threshold:
        st.caption(
            f"Verdict thresholds: REAL <= {result.real_threshold:.2f}, "
            f"FAKE >= {result.fake_threshold:.2f}, otherwise INCONCLUSIVE."
        )
    if result.risk_explanation:
        st.caption(result.risk_explanation)

    st.write(result.summary)
    render_probability_chart(result)

    if result.frame_scores:
        frame_df = pd.DataFrame(
            [
                {
                    "Frame": score.index,
                    "Time (s)": score.timestamp_seconds,
                    "Verdict": score.verdict or "N/A",
                    "Suspicious": "Yes" if score.suspicious else "No",
                    "Face": "Yes" if score.face_detected else "No",
                    "Source": score.analysis_source or "n/a",
                    "Fake probability (%)": round(score.fake_probability * 100.0, 1),
                    "Real probability (%)": round(score.real_probability * 100.0, 1),
                    "Full-frame fake (%)": (
                        round(score.full_frame_fake_probability * 100.0, 1)
                        if score.full_frame_fake_probability is not None
                        else np.nan
                    ),
                    "Notes": score.notes,
                }
                for score in result.frame_scores
            ]
        )
        st.dataframe(frame_df, use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)
