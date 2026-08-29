"""Load SnakeGuard + YOLOv8s and run paired inference."""

from __future__ import annotations

import base64
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_REPO = "Arhum049/snakeguard-yolov8s"
HF_FILE = "best_fixed.pt"
CONF_THRESHOLD = 0.25
IMAGE_SIZE = 640
SNAKE_LABEL = "snake"

snakeguard_model: YOLO | None = None
yolov8_model: YOLO | None = None
device: str = "cpu"
snakeguard_weights: Path | None = None


def _resolve_device() -> str:
    override = os.environ.get("DEVICE", "").strip().lower()
    if override in {"cpu", "cuda"}:
        if override == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return override
    return "cuda" if torch.cuda.is_available() else "cpu"


def _download_weights(dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=HF_REPO,
        filename=HF_FILE,
        local_dir=str(dest.parent),
    )
    downloaded_path = Path(downloaded)
    if downloaded_path.resolve() != dest.resolve():
        shutil.copy2(downloaded_path, dest)
    return dest.resolve()


def resolve_snakeguard_weights() -> Path:
    env = os.environ.get("SNAKEGUARD_WEIGHTS", "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    candidates.append(PROJECT_ROOT / "models" / "best.pt")
    candidates.append(PROJECT_ROOT / "models" / "best_fixed.pt")
    candidates.append(
        PROJECT_ROOT / "runs" / "detect" / "replay_finetune" / "weights" / "best.pt"
    )

    for path in candidates:
        if path.is_file():
            return path.resolve()

    dest = Path(env) if env else (PROJECT_ROOT / "models" / "best.pt")
    return _download_weights(dest)


def _clean_class_name(name: str) -> str:
    text = str(name).replace("`", "").replace("´", "").replace("'", "")
    compact = "".join(text.split())
    if compact.lower() == "snake":
        return "Snake"
    return text.strip()


def _normalized_names(model: YOLO) -> dict:
    raw = model.names
    items = raw.items() if isinstance(raw, dict) else enumerate(raw)
    names = {int(idx): _clean_class_name(label) for idx, label in items}
    if 80 in names:
        names[80] = "Snake"
    return names


def _apply_display_names(model: YOLO) -> None:
    # YOLO.names is a read-only property in Ultralytics >=8.3; write the
    # cleaned labels onto the inner DetectionModel (and predictor if present).
    names = _normalized_names(model)
    inner = getattr(model, "model", None)
    if inner is not None:
        inner.names = names
    predictor = getattr(model, "predictor", None)
    pred_model = getattr(predictor, "model", None) if predictor is not None else None
    if pred_model is not None:
        pred_model.names = names


def _is_snake_label(label: str) -> bool:
    return _clean_class_name(label).lower() == SNAKE_LABEL


def load_models() -> None:
    global snakeguard_model, yolov8_model, device, snakeguard_weights

    device = _resolve_device()
    snakeguard_weights = resolve_snakeguard_weights()
    snakeguard_model = YOLO(str(snakeguard_weights))
    yolov8_model = YOLO("yolov8s.pt")
    _apply_display_names(snakeguard_model)
    _apply_display_names(yolov8_model)


def models_ready() -> bool:
    return snakeguard_model is not None and yolov8_model is not None


def _encode_plot(result) -> str:
    # PIL avoids OpenCV Hershey glyphs that render "Snake" as "Sna`ke".
    plotted = result.plot(pil=True)
    if plotted.ndim == 3 and plotted.shape[2] == 3:
        plotted = cv2.cvtColor(plotted, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", plotted, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode annotated image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_detections(result, model: YOLO) -> list[dict]:
    detections: list[dict] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    names = _normalized_names(model)
    for box in boxes:
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
        detections.append(
            {
                "label": _clean_class_name(label),
                "confidence": round(float(box.conf[0]), 4),
                "box": xyxy,
            }
        )
    return detections


def _predict(model: YOLO, image: np.ndarray) -> dict:
    results = model.predict(
        source=image,
        device=device,
        conf=CONF_THRESHOLD,
        imgsz=IMAGE_SIZE,
        verbose=False,
    )
    result = results[0]
    result.names = _normalized_names(model)
    return {
        "image_b64": _encode_plot(result),
        "detections": _extract_detections(result, model),
    }


def run_inference(image_bytes: bytes) -> dict:
    if not models_ready():
        raise RuntimeError("Models are not loaded")

    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")

    snakeguard = _predict(snakeguard_model, image)
    yolov8 = _predict(yolov8_model, image)

    snake_dets = [
        d for d in snakeguard["detections"] if _is_snake_label(d["label"])
    ]
    return {
        "snake_detected": len(snake_dets) > 0,
        "snake_count": len(snake_dets),
        "snakeguard": snakeguard,
        "yolov8": yolov8,
    }
