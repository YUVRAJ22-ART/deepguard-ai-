from pathlib import Path
from typing import Dict

import pandas as pd

from .config import HISTORY_PATH
from .detection import DetectionResult
from .video_utils import VideoMetadata


COLUMNS = [
    "timestamp",
    "filename",
    "verdict",
    "confidence",
    "is_demonstration",
    "model_name",
    "frames_analyzed",
    "duration_seconds",
    "fps",
    "width",
    "height",
    "file_size_mb",
    "avg_suspicion",
    "fake_probability",
    "real_probability",
    "inconclusive_frames",
    "faces_detected",
    "model_backend",
    "fake_threshold",
    "real_threshold",
    "disclaimer",
    "suspicious_frames",
    "risk_score",
    "risk_explanation",
    "aggregation_method",
    "summary",
]


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    for column in COLUMNS:
        if column not in df.columns:
            df[column] = ""
    return df[COLUMNS]


def load_history() -> pd.DataFrame:
    if not HISTORY_PATH.exists():
        return pd.DataFrame(columns=COLUMNS)
    try:
        df = pd.read_csv(HISTORY_PATH)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=COLUMNS)
    return _ensure_columns(df).sort_values("timestamp", ascending=False).reset_index(drop=True)


def append_result(result: DetectionResult, metadata: VideoMetadata) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    avg_suspicion = ""
    if result.frame_scores:
        avg_suspicion = round(sum(score.suspicion for score in result.frame_scores) / len(result.frame_scores), 2)

    record: Dict[str, object] = {
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "filename": metadata.filename,
        "verdict": result.verdict,
        "confidence": result.confidence,
        "is_demonstration": result.is_demonstration,
        "model_name": result.model_name,
        "frames_analyzed": result.frames_analyzed,
        "duration_seconds": metadata.duration_seconds,
        "fps": metadata.fps,
        "width": metadata.width,
        "height": metadata.height,
        "file_size_mb": round(metadata.size_bytes / (1024 * 1024), 2),
        "avg_suspicion": avg_suspicion,
        "fake_probability": result.fake_probability,
        "real_probability": result.real_probability,
        "inconclusive_frames": result.inconclusive_frames,
        "faces_detected": result.faces_detected,
        "model_backend": result.model_backend,
        "fake_threshold": result.fake_threshold,
        "real_threshold": result.real_threshold,
        "disclaimer": result.disclaimer,
        "suspicious_frames": result.suspicious_frames,
        "risk_score": result.risk_score,
        "risk_explanation": result.risk_explanation,
        "aggregation_method": result.aggregation_method,
        "summary": result.summary,
    }

    new_row = pd.DataFrame([record], columns=COLUMNS)
    if HISTORY_PATH.exists():
        try:
            existing = pd.read_csv(HISTORY_PATH)
            combined = pd.concat([existing, new_row], ignore_index=True)
        except pd.errors.EmptyDataError:
            combined = new_row
    else:
        combined = new_row

    _ensure_columns(combined).to_csv(HISTORY_PATH, index=False)


def clear_history() -> None:
    try:
        HISTORY_PATH.unlink()
    except FileNotFoundError:
        pass
