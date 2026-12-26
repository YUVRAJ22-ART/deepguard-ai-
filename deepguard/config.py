import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
HISTORY_PATH = DATA_DIR / "history.csv"

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi"}
DEFAULT_MAX_FRAMES = 8
MAX_FRAMES_LIMIT = 16

MODEL_PATH = os.getenv("DEEPGUARD_MODEL_PATH", "").strip()
MODEL_ID = os.getenv("DEEPGUARD_MODEL_ID", "dima806/deepfake_vs_real_image_detection").strip()
DETECTOR_BACKEND = os.getenv("DEEPGUARD_DETECTOR", "").strip().lower()

FACE_CROP_ENABLED = os.getenv("DEEPGUARD_FACE_CROP", "1").strip().lower() not in {"0", "false", "no", "off"}
FACE_CROP_MARGIN = float(os.getenv("DEEPGUARD_FACE_CROP_MARGIN", "0.30"))
FAKE_THRESHOLD = float(os.getenv("DEEPGUARD_FAKE_THRESHOLD", "0.60"))
REAL_THRESHOLD = float(os.getenv("DEEPGUARD_REAL_THRESHOLD", "0.40"))
DISAGREEMENT_THRESHOLD = float(os.getenv("DEEPGUARD_DISAGREEMENT_THRESHOLD", "0.50"))
RISK_SUSPICIOUS_WEIGHT = float(os.getenv("DEEPGUARD_RISK_SUSPICIOUS_WEIGHT", "0.50"))
FAKE_LABEL = os.getenv("DEEPGUARD_FAKE_LABEL", "").strip()
REAL_LABEL = os.getenv("DEEPGUARD_REAL_LABEL", "").strip()
