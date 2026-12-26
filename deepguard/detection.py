from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, Tuple, Union

import cv2
import numpy as np

from .config import DETECTOR_BACKEND, FAKE_THRESHOLD, MODEL_PATH, REAL_THRESHOLD
from .video_utils import FrameSample, VideoMetadata


class ModelUnavailableError(RuntimeError):
    pass


class ModelNotConfiguredError(ModelUnavailableError):
    pass


@dataclass
class FrameScore:
    index: int
    timestamp_seconds: float
    suspicion: float
    blur: float
    brightness: float
    fake_probability: float = 0.0
    real_probability: float = 0.0
    verdict: str = ""
    face_detected: bool = False
    face_box: Optional[Tuple[int, int, int, int]] = None
    notes: str = ""
    suspicious: bool = False
    full_frame_fake_probability: Optional[float] = None
    analysis_source: str = ""
    quality_flags: str = ""


@dataclass
class DetectionResult:
    verdict: str
    confidence: float
    is_demonstration: bool
    model_name: str
    summary: str
    frames_analyzed: int
    frame_scores: List[FrameScore] = field(default_factory=list)
    fake_probability: float = 0.0
    real_probability: float = 0.0
    inconclusive_frames: int = 0
    faces_detected: int = 0
    model_backend: str = ""
    fake_threshold: float = 0.0
    real_threshold: float = 0.0
    disclaimer: str = ""
    suspicious_frames: int = 0
    risk_score: float = 0.0
    risk_explanation: str = ""
    aggregation_method: str = ""


class Detector(Protocol):
    def analyze(self, frames: Sequence[FrameSample], metadata: VideoMetadata) -> DetectionResult:
        ...


def verdict_for_fake_probability(fake_probability: float, fake_threshold: float, real_threshold: float) -> str:
    if fake_probability >= fake_threshold:
        return "FAKE"
    if fake_probability <= real_threshold:
        return "REAL"
    return "INCONCLUSIVE"


def confidence_for_probabilities(fake_probability: float, real_probability: float) -> float:
    return round(max(fake_probability, real_probability) * 100.0, 1)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


class HeuristicDemoDetector:
    MODEL_NAME = "heuristic-demo-v1"

    def analyze(self, frames: Sequence[FrameSample], metadata: VideoMetadata) -> DetectionResult:
        if not frames:
            raise ValueError("No frames were provided to the detector.")

        scores: List[FrameScore] = []
        for frame in frames:
            gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(gray.mean())
            contrast = float(gray.std())
            smoothed = cv2.GaussianBlur(gray, (0, 0), 1.0)
            noise = float(np.mean(np.abs(gray.astype(np.float32) - smoothed.astype(np.float32))))
            suspicion = self._suspicion_score(blur, brightness, contrast, noise)
            fake_probability = round(suspicion / 100.0, 4)
            scores.append(
                FrameScore(
                    index=frame.index,
                    timestamp_seconds=frame.timestamp_seconds,
                    suspicion=round(suspicion, 2),
                    blur=round(blur, 2),
                    brightness=round(brightness, 2),
                    fake_probability=fake_probability,
                    real_probability=round(1.0 - fake_probability, 4),
                    verdict="INCONCLUSIVE",
                    face_detected=False,
                    face_box=None,
                    notes="demonstration heuristic only",
                )
            )

        average_suspicion = float(np.mean([score.suspicion for score in scores]))
        fake_probability = round(average_suspicion / 100.0, 4)

        return DetectionResult(
            verdict="INCONCLUSIVE",
            confidence=50.0,
            is_demonstration=True,
            model_name=self.MODEL_NAME,
            summary=(
                "Demonstration heuristic only: blur, brightness, contrast, and noise cues were "
                "computed for UI testing. This is not a trained deepfake model and cannot verify authenticity."
            ),
            frames_analyzed=len(frames),
            frame_scores=scores,
            fake_probability=fake_probability,
            real_probability=round(1.0 - fake_probability, 4),
            inconclusive_frames=len(frames),
            faces_detected=0,
            model_backend="heuristic-demo",
            fake_threshold=0.0,
            real_threshold=0.0,
            disclaimer="Heuristic demonstration output is not a genuine AI detection result.",
            suspicious_frames=0,
            risk_score=50.0,
            risk_explanation="Heuristic demo does not compute a video-level risk score.",
            aggregation_method="heuristic demo",
        )

    def _suspicion_score(self, blur: float, brightness: float, contrast: float, noise: float) -> float:
        blur_component = 1.0 - _clip01((blur - 20.0) / (320.0 - 20.0))
        brightness_component = _clip01(abs(brightness - 118.0) / 70.0)
        contrast_component = 1.0 - _clip01(contrast / 60.0)
        noise_component = _clip01(noise / 18.0)
        weighted = (
            0.35 * blur_component
            + 0.20 * brightness_component
            + 0.20 * contrast_component
            + 0.25 * noise_component
        )
        return 100.0 * weighted

    def _confidence_for_verdict(self, average_suspicion: float, is_fake: bool) -> float:
        raw = average_suspicion if is_fake else 100.0 - average_suspicion
        return round(max(5.0, min(95.0, raw)), 1)


class PretrainedModelDetector:
    def __init__(self, model_path: Union[str, Path]):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Configured model was not found: {self.model_path}")
        self.session = None
        self.input_name: Optional[str] = None
        self.input_width = 224
        self.input_height = 224
        self._load_model()

    def _load_model(self) -> None:
        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            self._load_onnx()
            return
        raise NotImplementedError(
            "PretrainedModelDetector currently supports .onnx models. "
            "Convert your model to ONNX or extend this adapter for .pt/.pth architectures."
        )

    def _load_onnx(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "The configured model is ONNX, but onnxruntime is not installed. "
                "Install it with: python -m pip install onnxruntime"
            ) from exc

        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        input_info = self.session.get_inputs()[0]
        self.input_name = input_info.name
        shape = input_info.shape
        if len(shape) >= 4:
            height = shape[2]
            width = shape[3]
            if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
                self.input_height = height
                self.input_width = width

    def analyze(self, frames: Sequence[FrameSample], metadata: VideoMetadata) -> DetectionResult:
        if not frames:
            raise ValueError("No frames were provided to the detector.")
        if self.session is None or self.input_name is None:
            raise ModelNotConfiguredError("The pretrained model session is not initialized.")

        batch = np.stack([self._preprocess(frame.image) for frame in frames]).astype(np.float32)
        outputs = self.session.run(None, {self.input_name: batch})
        raw = np.asarray(outputs[0], dtype=np.float32)
        raw = np.squeeze(raw)
        batch_size = len(frames)
        if raw.ndim == 0:
            raw = raw.reshape(1, 1)
        elif raw.ndim == 1:
            if raw.shape[0] == batch_size:
                raw = raw.reshape(-1, 1)
            elif raw.shape[0] == 2 and batch_size == 1:
                raw = raw.reshape(1, 2)
            else:
                raise ValueError(f"Unsupported model output shape: {raw.shape}")
        elif raw.ndim != 2:
            raise ValueError(f"Unsupported model output shape: {raw.shape}")

        fake_probabilities = self._fake_probabilities(raw)
        real_probabilities = 1.0 - fake_probabilities
        mean_fake_probability = float(np.mean(fake_probabilities))
        mean_real_probability = float(np.mean(real_probabilities))
        verdict = verdict_for_fake_probability(mean_fake_probability, FAKE_THRESHOLD, REAL_THRESHOLD)
        confidence = confidence_for_probabilities(mean_fake_probability, mean_real_probability)

        frame_scores = []
        for position, frame in enumerate(frames):
            frame_fake_probability = float(fake_probabilities[position])
            frame_real_probability = float(real_probabilities[position])
            frame_scores.append(
                FrameScore(
                    index=frame.index,
                    timestamp_seconds=frame.timestamp_seconds,
                    suspicion=round(frame_fake_probability * 100.0, 2),
                    blur=0.0,
                    brightness=0.0,
                    fake_probability=round(frame_fake_probability, 4),
                    real_probability=round(frame_real_probability, 4),
                    verdict=verdict_for_fake_probability(frame_fake_probability, FAKE_THRESHOLD, REAL_THRESHOLD),
                    face_detected=False,
                    face_box=None,
                    notes="full frame analyzed",
                )
            )

        inconclusive_frames = sum(1 for score in frame_scores if score.verdict == "INCONCLUSIVE")

        return DetectionResult(
            verdict=verdict,
            confidence=confidence,
            is_demonstration=False,
            model_name=self.model_path.name,
            summary=(
                f"ONNX model '{self.model_path.name}' returned a mean fake probability of "
                f"{mean_fake_probability:.3f} across {len(frames)} frames."
            ),
            frames_analyzed=len(frames),
            frame_scores=frame_scores,
            fake_probability=round(mean_fake_probability, 4),
            real_probability=round(mean_real_probability, 4),
            inconclusive_frames=inconclusive_frames,
            faces_detected=0,
            model_backend="onnx",
            fake_threshold=FAKE_THRESHOLD,
            real_threshold=REAL_THRESHOLD,
            disclaimer="ONNX model output indicates likelihood of manipulation; it is not proof of authenticity or falsification.",
            suspicious_frames=0,
            risk_score=confidence,
            risk_explanation="ONNX backend uses mean frame probability; suspicious-frame guard is Hugging Face only.",
            aggregation_method="mean",
        )

    def _preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image_rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (normalized - mean) / std
        return normalized.transpose(2, 0, 1)

    def _fake_probabilities(self, raw: np.ndarray) -> np.ndarray:
        if raw.shape[1] == 2:
            if np.all(raw >= -1e-6) and np.allclose(raw.sum(axis=1), 1.0, atol=1e-3):
                probabilities = raw
            else:
                probabilities = self._softmax(raw)
            return probabilities[:, 1]
        if raw.shape[1] == 1:
            values = raw[:, 0]
            if np.all((values >= 0.0) & (values <= 1.0)):
                return values
            clipped = np.clip(values, -60.0, 60.0)
            return 1.0 / (1.0 + np.exp(-clipped))
        raise ValueError(
            "Model output must have shape (batch, 1) for a fake probability/logit "
            "or (batch, 2) for [real, fake] probabilities/logits."
        )

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def get_detector() -> Detector:
    backend = DETECTOR_BACKEND
    if not backend:
        backend = "onnx" if MODEL_PATH and MODEL_PATH.lower() not in {"none", "null"} else "huggingface"

    if backend in {"huggingface", "hf", "transformers"}:
        from .hf_detector import HuggingFaceDeepfakeDetector

        return HuggingFaceDeepfakeDetector()

    if backend == "onnx":
        if not MODEL_PATH or MODEL_PATH.lower() in {"none", "null"}:
            raise ModelUnavailableError("ONNX backend selected but DEEPGUARD_MODEL_PATH is not set.")
        return PretrainedModelDetector(MODEL_PATH)

    if backend == "heuristic":
        return HeuristicDemoDetector()

    raise ModelUnavailableError(
        f"Unknown DEEPGUARD_DETECTOR backend '{backend}'. Use 'huggingface', 'onnx', or 'heuristic'."
    )
