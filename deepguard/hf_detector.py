from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .config import (
    DISAGREEMENT_THRESHOLD,
    FACE_CROP_ENABLED,
    FACE_CROP_MARGIN,
    FAKE_LABEL,
    FAKE_THRESHOLD,
    MODEL_ID,
    REAL_LABEL,
    REAL_THRESHOLD,
    RISK_SUSPICIOUS_WEIGHT,
)
from .detection import DetectionResult, FrameScore, ModelUnavailableError
from .face_utils import detect_face_crop
from .video_utils import FrameSample, VideoMetadata


class HuggingFaceDeepfakeDetector:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        face_crop_enabled: bool = FACE_CROP_ENABLED,
        face_crop_margin: float = FACE_CROP_MARGIN,
        fake_threshold: float = FAKE_THRESHOLD,
        real_threshold: float = REAL_THRESHOLD,
        fake_label: str = FAKE_LABEL,
        real_label: str = REAL_LABEL,
        disagreement_threshold: float = DISAGREEMENT_THRESHOLD,
        risk_suspicious_weight: float = RISK_SUSPICIOUS_WEIGHT,
    ):
        if not (0.0 <= real_threshold < fake_threshold <= 1.0):
            raise ValueError("Thresholds must satisfy 0 <= REAL_THRESHOLD < FAKE_THRESHOLD <= 1.")
        if not (0.0 <= disagreement_threshold <= 1.0):
            raise ValueError("DEEPGUARD_DISAGREEMENT_THRESHOLD must be between 0 and 1.")
        if not (0.0 <= risk_suspicious_weight <= 1.0):
            raise ValueError("DEEPGUARD_RISK_SUSPICIOUS_WEIGHT must be between 0 and 1.")

        self.model_id = model_id
        self.face_crop_enabled = face_crop_enabled
        self.face_crop_margin = face_crop_margin
        self.fake_threshold = fake_threshold
        self.real_threshold = real_threshold
        self.fake_label_override = fake_label
        self.real_label_override = real_label
        self.disagreement_threshold = disagreement_threshold
        self.risk_suspicious_weight = risk_suspicious_weight
        self.device = "cpu"
        self.model = None
        self.processor = None
        self.fake_label_id: Optional[int] = None
        self.real_label_id: Optional[int] = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise ModelUnavailableError(
                "The pretrained detector requires PyTorch and Transformers. "
                "Install them with: python -m pip install torch transformers"
            ) from exc

        self.torch = torch
        try:
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageClassification.from_pretrained(self.model_id)
        except Exception as exc:
            raise ModelUnavailableError(
                f"Could not load pretrained model '{self.model_id}'. "
                "Check your internet connection and Hugging Face access. "
                f"Original error: {exc}"
            ) from exc

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        self._resolve_label_ids()

    def _resolve_label_ids(self) -> None:
        config = getattr(self.model, "config", None)
        id2label = getattr(config, "id2label", {}) or {}
        if id2label:
            id2label = {int(key): str(value) for key, value in id2label.items()}
        else:
            label2id = getattr(config, "label2id", {}) or {}
            id2label = {int(value): str(key) for key, value in label2id.items()}

        self.fake_label_id = self._find_label_id(id2label, self.fake_label_override, ["fake", "deepfake", "generated", "manipulated", "ai"])
        self.real_label_id = self._find_label_id(id2label, self.real_label_override, ["real", "authentic", "original", "genuine"])

        if self.fake_label_id is None or self.real_label_id is None:
            raise ModelUnavailableError(
                f"Could not determine REAL/FAKE label mapping for model '{self.model_id}'. "
                "Set DEEPGUARD_FAKE_LABEL and DEEPGUARD_REAL_LABEL to match the model's id2label values."
            )

    def _find_label_id(self, id2label: dict, override: str, candidates: List[str]) -> Optional[int]:
        if override:
            override_lower = override.lower()
            for label_id, label in id2label.items():
                if str(label).lower() == override_lower:
                    return label_id
        for label_id, label in id2label.items():
            label_lower = str(label).lower()
            if any(candidate in label_lower for candidate in candidates):
                return label_id
        return None

    def analyze(self, frames: Sequence[FrameSample], metadata: VideoMetadata) -> DetectionResult:
        if not frames:
            raise ValueError("No frames were provided to the detector.")
        if self.model is None or self.processor is None:
            raise ModelUnavailableError("The pretrained model is not initialized.")

        prepared_images = []
        frame_meta = []
        for frame in frames:
            crop, face_box = (None, None)
            if self.face_crop_enabled:
                crop, face_box = detect_face_crop(frame.image, margin=self.face_crop_margin)

            if crop is not None:
                primary_image = crop
                context_image = frame.image
                analysis_source = "face_crop+full_frame"
            else:
                primary_image = frame.image
                context_image = None
                analysis_source = "full_frame"

            prepared_images.append(Image.fromarray(primary_image).convert("RGB"))
            primary_index = len(prepared_images) - 1
            context_index = None
            if context_image is not None:
                prepared_images.append(Image.fromarray(context_image).convert("RGB"))
                context_index = len(prepared_images) - 1

            frame_meta.append(
                {
                    "face_detected": crop is not None,
                    "face_box": face_box,
                    "analysis_source": analysis_source,
                    "primary_index": primary_index,
                    "context_index": context_index,
                    "quality_flags": self._quality_flags(primary_image),
                }
            )

        inputs = self.processor(images=prepared_images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with self.torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = self.torch.softmax(logits, dim=-1).detach().cpu().numpy()

        if self.fake_label_id is None or self.real_label_id is None:
            raise ModelUnavailableError("Model label IDs are not resolved.")
        if probabilities.shape[1] <= max(self.fake_label_id, self.real_label_id):
            raise ModelUnavailableError(
                f"Model output has {probabilities.shape[1]} classes, but label IDs "
                f"{self.fake_label_id}/{self.real_label_id} were expected."
            )

        frame_scores: List[FrameScore] = []
        primary_fake_probabilities: List[float] = []
        primary_real_probabilities: List[float] = []
        verdicts: List[str] = []

        for position, frame in enumerate(frames):
            meta = frame_meta[position]
            primary_probs = probabilities[meta["primary_index"]]
            fake_probability = float(primary_probs[self.fake_label_id])
            real_probability = float(primary_probs[self.real_label_id])

            context_fake_probability = None
            context_verdict = None
            if meta["context_index"] is not None:
                context_probs = probabilities[meta["context_index"]]
                context_fake_probability = float(context_probs[self.fake_label_id])
                context_verdict = self._verdict_for_probability(context_fake_probability)

            primary_verdict = self._verdict_for_probability(fake_probability)
            disagreement = (
                abs(fake_probability - context_fake_probability)
                if context_fake_probability is not None
                else 0.0
            )

            verdict = primary_verdict
            suspicious = False
            notes = []
            if meta["face_detected"]:
                notes.append("face crop analyzed")
                if context_fake_probability is not None:
                    notes.append("full-frame context analyzed")
            else:
                notes.append("no face detected; full frame analyzed")
            if meta["quality_flags"]:
                notes.append(meta["quality_flags"])

            if context_fake_probability is not None and disagreement >= self.disagreement_threshold:
                suspicious = True
                verdict = "INCONCLUSIVE"
                notes.append(f"face/full-frame disagreement {disagreement:.2f}; treated as inconclusive")
            elif context_fake_probability is not None and primary_verdict == "FAKE" and context_verdict == "REAL":
                suspicious = True
                verdict = "INCONCLUSIVE"
                notes.append("face crop suggests fake but full frame suggests real; treated as inconclusive")
            elif context_fake_probability is not None and primary_verdict == "REAL" and context_verdict == "FAKE":
                suspicious = True
                verdict = "INCONCLUSIVE"
                notes.append("full frame suggests fake but face crop suggests real; treated as inconclusive")

            frame_scores.append(
                FrameScore(
                    index=frame.index,
                    timestamp_seconds=frame.timestamp_seconds,
                    suspicion=round(fake_probability * 100.0, 2),
                    blur=0.0,
                    brightness=0.0,
                    fake_probability=round(fake_probability, 4),
                    real_probability=round(real_probability, 4),
                    verdict=verdict,
                    face_detected=bool(meta["face_detected"]),
                    face_box=meta["face_box"],
                    notes="; ".join(notes),
                    suspicious=suspicious,
                    full_frame_fake_probability=(
                        round(context_fake_probability, 4) if context_fake_probability is not None else None
                    ),
                    analysis_source=meta["analysis_source"],
                    quality_flags=meta["quality_flags"],
                )
            )
            primary_fake_probabilities.append(fake_probability)
            primary_real_probabilities.append(real_probability)
            verdicts.append(verdict)

        robust_fake_probability = float(np.median(primary_fake_probabilities))
        robust_real_probability = float(np.median(primary_real_probabilities))
        mean_fake_probability = float(np.mean(primary_fake_probabilities))
        overall_verdict = self._verdict_for_probability(robust_fake_probability)
        confidence = self._confidence_for_probabilities(robust_fake_probability, robust_real_probability)
        inconclusive_frames = sum(1 for verdict in verdicts if verdict == "INCONCLUSIVE")
        faces_detected = sum(1 for item in frame_meta if item["face_detected"])
        suspicious_frames = sum(1 for score in frame_scores if score.suspicious)
        suspicious_rate = suspicious_frames / len(frame_scores) if frame_scores else 0.0
        risk_score = round(
            100.0 * min(1.0, robust_fake_probability + self.risk_suspicious_weight * suspicious_rate),
            1,
        )
        risk_explanation = (
            f"Risk score combines the robust median fake probability ({robust_fake_probability:.3f}) "
            f"with a bounded bonus for suspicious frames ({suspicious_frames}/{len(frame_scores)}, "
            f"weight {self.risk_suspicious_weight:.2f}). "
            "It is a screening score, not a calibrated probability."
        )

        summary = (
            f"{self.model_id} analyzed {len(frames)} frames "
            f"({faces_detected} with detected faces). Robust median fake probability "
            f"{robust_fake_probability:.3f} (mean {mean_fake_probability:.3f}); "
            f"verdict {overall_verdict}; suspicious frames {suspicious_frames}; "
            f"risk score {risk_score:.1f}. This is a model prediction, not verified authenticity."
        )

        return DetectionResult(
            verdict=overall_verdict,
            confidence=confidence,
            is_demonstration=False,
            model_name=self.model_id,
            summary=summary,
            frames_analyzed=len(frames),
            frame_scores=frame_scores,
            fake_probability=round(robust_fake_probability, 4),
            real_probability=round(robust_real_probability, 4),
            inconclusive_frames=inconclusive_frames,
            faces_detected=faces_detected,
            model_backend="huggingface-transformers",
            fake_threshold=self.fake_threshold,
            real_threshold=self.real_threshold,
            disclaimer="Model output indicates likelihood of manipulation; it is not proof of authenticity or falsification.",
            suspicious_frames=suspicious_frames,
            risk_score=risk_score,
            risk_explanation=risk_explanation,
            aggregation_method=(
                "median + face/full-frame disagreement guard "
                f"(threshold {self.disagreement_threshold:.2f})"
            ),
        )

    def _quality_flags(self, analysis_image: np.ndarray) -> str:
        flags = []
        height, width = analysis_image.shape[:2]
        if min(height, width) < 96:
            flags.append("small analysis crop")
        gray = cv2.cvtColor(analysis_image, cv2.COLOR_RGB2GRAY)
        brightness = float(gray.mean())
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if brightness < 35.0 or brightness > 220.0:
            flags.append("extreme brightness")
        if blur < 25.0:
            flags.append("blurry analysis crop")
        return "; ".join(flags)

    def _verdict_for_probability(self, fake_probability: float) -> str:
        if fake_probability >= self.fake_threshold:
            return "FAKE"
        if fake_probability <= self.real_threshold:
            return "REAL"
        return "INCONCLUSIVE"

    def _confidence_for_probabilities(self, fake_probability: float, real_probability: float) -> float:
        return round(max(fake_probability, real_probability) * 100.0, 1)
