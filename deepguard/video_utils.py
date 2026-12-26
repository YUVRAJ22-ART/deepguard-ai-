from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np


class VideoProcessingError(Exception):
    pass


@dataclass
class VideoMetadata:
    path: Path
    filename: str
    duration_seconds: float
    fps: float
    frame_count: int
    width: int
    height: int
    size_bytes: int


@dataclass
class FrameSample:
    index: int
    timestamp_seconds: float
    image: np.ndarray


def probe_video(video_path: Union[str, Path]) -> VideoMetadata:
    path = Path(video_path)
    if not path.exists():
        raise VideoProcessingError(f"Video file not found: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoProcessingError("OpenCV could not open this video. Try re-exporting it as MP4 with H.264 video and AAC audio.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

    return VideoMetadata(
        path=path,
        filename=path.name,
        duration_seconds=round(duration, 2),
        fps=round(fps, 2),
        frame_count=frame_count,
        width=width,
        height=height,
        size_bytes=path.stat().st_size,
    )


def extract_frames(video_path: Union[str, Path], max_frames: int = 8) -> Tuple[VideoMetadata, List[FrameSample]]:
    metadata = probe_video(video_path)
    path = metadata.path
    max_frames = max(1, min(int(max_frames), 32))

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoProcessingError("OpenCV could not open this video for frame extraction.")

    total_frames = metadata.frame_count
    if total_frames <= 0:
        total_frames = 0
        while True:
            ret, _ = capture.read()
            if not ret:
                break
            total_frames += 1
        capture.release()
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise VideoProcessingError("OpenCV could not reopen this video for frame extraction.")

    if total_frames <= 0:
        capture.release()
        raise VideoProcessingError("No readable frames were found in this video.")

    sample_count = min(max_frames, total_frames)
    indices = sorted(set(np.linspace(0, total_frames - 1, num=sample_count, dtype=int).tolist()))
    wanted = set(indices)
    fps = metadata.fps if metadata.fps > 0 else 30.0

    samples: List[FrameSample] = []
    for frame_index in range(total_frames):
        ret, frame_bgr = capture.read()
        if not ret:
            break
        if frame_index in wanted:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            samples.append(
                FrameSample(
                    index=frame_index,
                    timestamp_seconds=round(frame_index / fps, 2),
                    image=frame_rgb,
                )
            )
        if frame_index >= indices[-1]:
            break

    capture.release()

    if not samples:
        raise VideoProcessingError("Frame extraction completed but no frames were captured.")

    return metadata, samples
