
"""FastAPI service for YOLO object detection.

PowerShell:
    $env:YOLO_WEIGHTS = "runs/detect/custom_cat_dog/weights/best.pt"
    uvicorn app:app --reload

API documentation:
    http://127.0.0.1:8000/docs
"""

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


MAX_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
CONFIDENCE_THRESHOLD = 0.25


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load YOLO weights when the application starts."""
    weights_path = Path(os.getenv("YOLO_WEIGHTS", "best.pt"))

    if weights_path.is_file():
        app.state.model = YOLO(str(weights_path))
        print(f"YOLO model loaded: {weights_path}")
    else:
        app.state.model = None
        print(f"WARNING: Model weights not found: {weights_path}")

    yield

    app.state.model = None


app = FastAPI(
    title="Custom YOLO Detection API",
    description="Upload an image to detect objects using a trained YOLO model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def home():
    """Return API status."""
    return {
        "status": "ok",
        "service": "Custom YOLO Detection API",
    }


@app.get("/health")
def health():
    """Report whether model weights are available."""
    if app.state.model is None:
        return {
            "status": "unavailable",
            "model_loaded": False,
        }

    return {
        "status": "ready",
        "model_loaded": True,
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """Detect objects in an uploaded image."""
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Detection model is unavailable. Configure YOLO_WEIGHTS.",
        )

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, or WEBP image.",
        )

    content = await file.read(MAX_BYTES + 1)
    await file.close()

    if len(content) > MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit.",
        )

    try:
        with Image.open(io.BytesIO(content)) as uploaded_image:
            uploaded_image.load()
            image = uploaded_image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        )

    results = app.state.model.predict(
        source=image,
        conf=CONFIDENCE_THRESHOLD,
        verbose=False,
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            class_id = int(box.cls[0])

            detections.append(
                {
                    "class": result.names[class_id],
                    "confidence": round(float(box.conf[0]), 4),
                    "xyxy": [
                        round(value, 2)
                        for value in box.xyxy[0].tolist()
                    ],
                }
            )

    return {
        "count": len(detections),
        "detections": detections,
    }
