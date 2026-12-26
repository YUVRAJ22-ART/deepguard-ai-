# DeepGuard AI

DeepGuard AI is a Streamlit app for AI-assisted deepfake video screening. It supports MP4, MOV, and AVI uploads, shows a browser preview, extracts frames with OpenCV, detects faces, runs a pretrained Hugging Face image classifier on each frame, and stores detection history locally.

## Important limitation

DeepGuard produces **model predictions**, not verified authenticity. The default detector is the pretrained Hugging Face ViT model `dima806/deepfake_vs_real_image_detection`. Results are `REAL`, `FAKE`, or `INCONCLUSIVE` based on configurable probability thresholds. The model card warns about concept drift from newer generators, so borderline probabilities are intentionally mapped to `INCONCLUSIVE`. A legacy OpenCV heuristic is still available only when `DEEPGUARD_DETECTOR=heuristic` is set explicitly, and it is always marked as a demonstration.

## Features

- Upload MP4, MOV, or AVI videos
- In-app video preview
- Video metadata display: duration, resolution, FPS, file size
- Even frame extraction with OpenCV
- Face detection and face-crop analysis
- Frame-by-frame REAL / FAKE / INCONCLUSIVE predictions
- Overall fake and real probability scores
- Confidence visualization and verdict thresholds
- Face-crop plus full-frame context analysis
- Suspicious-frame highlighting for face/full-frame disagreement
- Robust median aggregation so one unusual frame cannot dominate the verdict
- Video-level risk score with explanation
- Frame-probability chart with threshold band and context line
- Persistent detection history in `data/history.csv`
- Pretrained Hugging Face detector with local model caching
- Optional ONNX backend for custom models
- Cybersecurity-themed dark UI

## Project structure

```text
deepguard-ai/
├── app.py                    # Streamlit user interface
├── requirements.txt          # Python dependencies
├── run_windows.bat           # Optional Windows launcher
├── README.md
├── deepguard/
│   ├── __init__.py
│   ├── config.py             # Paths, model IDs, thresholds, environment variables
│   ├── video_utils.py        # OpenCV video probing and frame extraction
│   ├── face_utils.py         # Haar-cascade face detection and cropping
│   ├── detection.py          # Detector contracts, verdict helpers, ONNX adapter, backend factory
│   ├── hf_detector.py        # Hugging Face pretrained model detector
│   ├── history.py            # CSV-backed detection history
│   └── ui.py                 # Cybersecurity theme and result rendering
└── data/
    └── history.csv           # Created after the first analysis
```

## Windows setup

Open PowerShell in the project folder:

```powershell
cd C:\Users\divjo\CascadeProjects\deepguard-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation scripts, use Command Prompt instead:

```bat
cd C:\Users\divjo\CascadeProjects\deepguard-ai
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Or double-click `run_windows.bat`.

Streamlit will usually open at `http://localhost:8501`.

The first analysis downloads the pretrained model from Hugging Face. Expect a one-time download for PyTorch/Transformers dependencies and the model weights. Later runs use the local Hugging Face cache.

## Using the app

1. Upload an MP4, MOV, or AVI file.
2. Review the video preview and metadata.
3. Choose how many frames to analyze in the sidebar.
4. Click **Extract frames and analyze**.
5. Review the overall verdict, fake/real probabilities, confidence, risk score, suspicious frames, frame-probability chart, frame-by-frame predictions, face detections, and saved history.

## Model configuration

The default backend is `huggingface` and uses `dima806/deepfake_vs_real_image_detection`, an Apache-2.0 ViT image classifier. For each extracted frame, DeepGuard detects the largest frontal face with OpenCV's Haar cascade. When a face is found it scores both the face crop and the full frame as context; when no face is found it scores the full frame only.

Useful environment variables:

```powershell
$env:DEEPGUARD_MODEL_ID="dima806/deepfake_vs_real_image_detection"
$env:DEEPGUARD_FACE_CROP="1"                 # set to 0 to disable face cropping
$env:DEEPGUARD_FACE_CROP_MARGIN="0.30"      # extra context around the face box
$env:DEEPGUARD_REAL_THRESHOLD="0.40"        # fake prob <= this => REAL
$env:DEEPGUARD_FAKE_THRESHOLD="0.60"        # fake prob >= this => FAKE
$env:DEEPGUARD_DISAGREEMENT_THRESHOLD="0.50" # face vs full-frame fake-prob gap that marks a frame suspicious
$env:DEEPGUARD_RISK_SUSPICIOUS_WEIGHT="0.50" # bounded bonus weight for suspicious frames in the risk score
$env:DEEPGUARD_FAKE_LABEL="Fake"            # optional label override
$env:DEEPGUARD_REAL_LABEL="Real"            # optional label override
```

Verdict logic:

- `fake_probability >= DEEPGUARD_FAKE_THRESHOLD` -> `FAKE`
- `fake_probability <= DEEPGUARD_REAL_THRESHOLD` -> `REAL`
- otherwise -> `INCONCLUSIVE`

Temporal robustness:

- When a face is detected, DeepGuard scores both the face crop and the full frame. If the two fake probabilities disagree by at least `DEEPGUARD_DISAGREEMENT_THRESHOLD`, the frame is marked suspicious and its verdict becomes `INCONCLUSIVE`.
- The overall verdict uses the **median** frame fake probability rather than the mean, so a single outlier frame has limited influence.
- The video-level **risk score** is `100 * min(1, median_fake_probability + DEEPGUARD_RISK_SUSPICIOUS_WEIGHT * suspicious_frame_rate)`. It is a screening score, not a calibrated probability.

Set `DEEPGUARD_DETECTOR=heuristic` only for UI testing. That backend is clearly marked as a demonstration and is not a genuine AI detector.

## Optional ONNX backend

To use a custom ONNX model instead of the Hugging Face model:

```powershell
python -m pip install onnxruntime
$env:DEEPGUARD_DETECTOR="onnx"
$env:DEEPGUARD_MODEL_PATH="C:\path\to\your_model.onnx"
streamlit run app.py
```

Expected ONNX contract:

- Input: NCHW float32 image batch, normalized with ImageNet mean/std.
- Input size is read from the model when static; otherwise it defaults to 224x224.
- Output option A: shape `(batch, 2)` for `[real, fake]` probabilities or logits.
- Output option B: shape `(batch, 1)` for a fake probability or logit.
- The same REAL/FAKE/INCONCLUSIVE thresholds are applied to the mean fake probability.

If your model uses a different preprocessing or output format, extend `PretrainedModelDetector` in `deepguard/detection.py`.

## Legacy heuristic demo

`HeuristicDemoDetector` is retained only for UI testing when `DEEPGUARD_DETECTOR=heuristic` is set. It computes deterministic OpenCV cues such as blur, brightness, contrast, and noise, but it is not a trained deepfake model and always returns `INCONCLUSIVE` with a demonstration label.

## Troubleshooting

- **Model download fails:** check internet access and Hugging Face availability; the first run downloads PyTorch, Transformers, and model weights.
- **CUDA out of memory:** the app uses CUDA automatically when available; set `CUDA_VISIBLE_DEVICES=""` to force CPU.
- **No faces detected:** frontal/profile faces, heavy occlusion, or small faces may be missed by the Haar cascade; frames fall back to full-frame analysis.
- **OpenCV cannot open the video:** re-export as MP4 with H.264 video and AAC audio.
- **MOV/AVI preview works but analysis fails:** codec support can vary by OpenCV build; MP4/H.264 is the safest format.
- **Long videos are slow:** reduce the number of frames in the sidebar. Frame extraction currently reads through the video sequentially, ViT inference is CPU-heavy without a GPU, and face frames are now scored with both face-crop and full-frame context.
- **History is not where expected:** it is stored at `data/history.csv` inside the project folder.
