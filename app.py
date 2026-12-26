import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image

from deepguard.config import (
    ALLOWED_EXTENSIONS,
    DEFAULT_MAX_FRAMES,
    DETECTOR_BACKEND,
    DISAGREEMENT_THRESHOLD,
    FACE_CROP_ENABLED,
    FAKE_THRESHOLD,
    HISTORY_PATH,
    MAX_FRAMES_LIMIT,
    MODEL_ID,
    MODEL_PATH,
    REAL_THRESHOLD,
    RISK_SUSPICIOUS_WEIGHT,
)
from deepguard.detection import DetectionResult, ModelUnavailableError, get_detector
from deepguard.history import append_result, clear_history, load_history
from deepguard.ui import inject_css, render_result
from deepguard.video_utils import VideoMetadata, extract_frames, probe_video


def save_uploaded_file(uploaded_file) -> Optional[Path]:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        st.error("Unsupported file type. Please upload an MP4, MOV, or AVI video.")
        return None

    signature = f"{uploaded_file.name}|{getattr(uploaded_file, 'size', 0)}|{getattr(uploaded_file, 'last_modified', 0)}"
    if st.session_state.get("upload_signature") == signature:
        existing_path = Path(st.session_state.get("upload_path", ""))
        if existing_path.exists():
            return existing_path

    uploads_dir = Path(tempfile.gettempdir()) / "deepguard_ai_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    try:
        uploaded_file.seek(0)
        data = uploaded_file.read()
    except Exception:
        data = uploaded_file.getvalue()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=uploads_dir)
    temp_file.write(data)
    temp_file.close()

    video_path = Path(temp_file.name)
    st.session_state["upload_signature"] = signature
    st.session_state["upload_path"] = str(video_path)
    st.session_state.pop("last_result", None)
    st.session_state.pop("frame_thumbnails", None)
    st.session_state.pop("frame_info", None)
    return video_path


def make_thumbnail(image_rgb: np.ndarray, max_width: int = 260) -> np.ndarray:
    pil_image = Image.fromarray(image_rgb)
    ratio = max_width / pil_image.width
    new_size = (max_width, max(1, int(pil_image.height * ratio)))
    pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
    return np.array(pil_image)


def render_history() -> None:
    st.divider()
    st.subheader("Detection history")
    history_df = load_history()

    if history_df.empty:
        st.caption("No analyses have been saved yet.")
        return

    display_columns = [
        "timestamp",
        "filename",
        "verdict",
        "confidence",
        "fake_probability",
        "real_probability",
        "faces_detected",
        "inconclusive_frames",
        "suspicious_frames",
        "risk_score",
        "model_name",
        "model_backend",
        "is_demonstration",
    ]
    display_df = history_df[display_columns].head(20).copy()
    display_df["confidence"] = display_df["confidence"].astype(float).round(1)
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download history CSV",
        data=history_df.to_csv(index=False),
        file_name="deepguard_history.csv",
        mime="text/csv",
    )


def render_video_metadata(metadata: VideoMetadata) -> None:
    columns = st.columns(4)
    columns[0].metric("Duration", f"{metadata.duration_seconds:.2f} s")
    columns[1].metric("Resolution", f"{metadata.width} x {metadata.height}")
    columns[2].metric("FPS", f"{metadata.fps:.2f}")
    columns[3].metric("Size", f"{metadata.size_bytes / (1024 * 1024):.2f} MB")


def render_frame_previews() -> None:
    thumbnails = st.session_state.get("frame_thumbnails")
    frame_info = st.session_state.get("frame_info")
    if not thumbnails or not frame_info:
        return

    last_result = st.session_state.get("last_result")
    st.subheader("Extracted frame preview")
    columns = st.columns(4)
    for position, thumbnail in enumerate(thumbnails):
        frame_index, timestamp = frame_info[position]
        caption = f"Frame {frame_index} @ {timestamp:.2f}s"
        if last_result is not None and position < len(last_result.frame_scores):
            score = last_result.frame_scores[position]
            caption += f" | {score.verdict or 'N/A'} | fake {score.fake_probability * 100.0:.0f}%"
            if score.face_detected:
                caption += " | face"
            if score.suspicious:
                caption += " | SUSPICIOUS"
        with columns[position % 4]:
            st.image(thumbnail, caption=caption, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="DeepGuard AI", layout="wide")
    inject_css()

    st.title("DeepGuard AI")
    st.caption("AI-assisted deepfake screening for video frames. Model outputs are predictions, not verified authenticity.")

    with st.sidebar:
        st.header("Detection settings")
        max_frames = st.slider(
            "Frames to analyze",
            min_value=3,
            max_value=MAX_FRAMES_LIMIT,
            value=DEFAULT_MAX_FRAMES,
            step=1,
        )

        if st.session_state.get("last_max_frames") != max_frames:
            st.session_state.pop("last_result", None)
            st.session_state.pop("frame_thumbnails", None)
            st.session_state.pop("frame_info", None)
            st.session_state["last_max_frames"] = max_frames

        st.divider()
        st.subheader("Model")
        backend = DETECTOR_BACKEND or ("onnx" if MODEL_PATH else "huggingface")
        st.caption(f"Backend: {backend}")
        if backend in {"huggingface", "hf", "transformers"}:
            st.caption(f"Model: {MODEL_ID}")
            st.caption("First analysis downloads the pretrained model from Hugging Face.")
        elif backend == "onnx":
            st.success(f"ONNX model: {MODEL_PATH}")
        else:
            st.info("Legacy heuristic demo backend.")
        st.caption(f"Face crop: {'enabled' if FACE_CROP_ENABLED else 'disabled'}")
        st.caption(f"Thresholds: REAL <= {REAL_THRESHOLD:.2f}, FAKE >= {FAKE_THRESHOLD:.2f}")
        st.caption(f"Disagreement guard: {DISAGREEMENT_THRESHOLD:.2f}")
        st.caption(f"Risk suspicious weight: {RISK_SUSPICIOUS_WEIGHT:.2f}")

        st.divider()
        st.subheader("History")
        st.caption(f"Stored at: {HISTORY_PATH}")
        if st.button("Clear history", use_container_width=True):
            clear_history()
            st.rerun()

    uploaded_file = st.file_uploader(
        "Upload a video",
        type=["mp4", "mov", "avi"],
        help="Supported formats: MP4, MOV, AVI. For best OpenCV compatibility, use H.264 MP4.",
    )

    if uploaded_file is None:
        st.info("Upload an MP4, MOV, or AVI video to begin analysis.")
        render_history()
        return

    video_path = save_uploaded_file(uploaded_file)
    if video_path is None:
        return

    st.video(str(video_path))

    try:
        metadata = probe_video(video_path)
    except Exception as exc:
        st.error(f"Could not read video metadata: {exc}")
        render_history()
        return

    render_video_metadata(metadata)

    st.markdown('<div class="dg-card">', unsafe_allow_html=True)
    st.subheader("Frame extraction")
    st.write(
        f"DeepGuard will sample up to {max_frames} frames evenly across "
        f"{metadata.frame_count if metadata.frame_count > 0 else 'an unknown number of'} frames."
    )

    if st.button("Extract frames and analyze", type="primary", use_container_width=True):
        try:
            with st.spinner("Reading video and extracting frames..."):
                analysis_metadata, frames = extract_frames(video_path, max_frames=max_frames)

            detector = get_detector()
            with st.spinner("Running detection module..."):
                result: DetectionResult = detector.analyze(frames, analysis_metadata)

            st.session_state["last_result"] = result
            st.session_state["frame_thumbnails"] = [make_thumbnail(frame.image) for frame in frames]
            st.session_state["frame_info"] = [(frame.index, frame.timestamp_seconds) for frame in frames]
            append_result(result, analysis_metadata)
            st.success("Analysis complete. Result and history updated.")
        except ModelUnavailableError as exc:
            st.error(str(exc))
            st.markdown(
                "**Setup required:** install the model dependencies with "
                "`python -m pip install torch transformers`, ensure you have internet access "
                "for the first Hugging Face download, or set `DEEPGUARD_DETECTOR=onnx` with "
                "`DEEPGUARD_MODEL_PATH` for a local ONNX model."
            )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)

    render_frame_previews()

    last_result = st.session_state.get("last_result")
    if last_result is not None:
        render_result(last_result)

    render_history()


if __name__ == "__main__":
    main()
