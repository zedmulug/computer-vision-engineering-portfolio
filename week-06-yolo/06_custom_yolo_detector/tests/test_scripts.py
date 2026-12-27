
"""Tests for the YOLO detection API."""

import io

from fastapi.testclient import TestClient
from PIL import Image

import app


import pytest
from unittest.mock import patch

import detect
import evaluate
import train


def test_home_endpoint():
    """The home endpoint should return API information."""
    with TestClient(app.app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_endpoint_without_model():
    """The health endpoint should report a missing model."""
    with TestClient(app.app) as client:
        app.app.state.model = None
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


def test_detect_without_model():
    """Detection should return HTTP 503 when weights are unavailable."""
    image = Image.new("RGB", (100, 100), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)

    with TestClient(app.app) as client:
        app.app.state.model = None

        response = client.post(
            "/detect",
            files={"file": ("test.jpg", buffer, "image/jpeg")},
        )

    assert response.status_code == 503


def test_detect_rejects_unsupported_file():
    """Detection should reject unsupported upload types."""
    with TestClient(app.app) as client:
        app.app.state.model = object()

        response = client.post(
            "/detect",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )

    assert response.status_code == 415


def test_detect_rejects_invalid_image():
    """Detection should reject corrupted image data."""
    with TestClient(app.app) as client:
        app.app.state.model = object()

        response = client.post(
            "/detect",
            files={"file": ("broken.jpg", b"not a real image", "image/jpeg")},
        )

    assert response.status_code == 400


def test_detect_rejects_oversized_image():
    """Detection should reject uploads larger than 10 MB."""
    large_content = b"x" * (app.MAX_BYTES + 1)

    with TestClient(app.app) as client:
        app.app.state.model = object()

        response = client.post(
            "/detect",
            files={"file": ("large.jpg", large_content, "image/jpeg")},
        )

    assert response.status_code == 413



def test_train_rejects_zero_epochs():
    """Training should reject zero epochs."""
    with patch(
        "sys.argv",
        ["train.py", "--epochs", "0"],
    ):
        with pytest.raises(SystemExit):
            train.parse_args()


def test_train_rejects_invalid_batch_size():
    """Training should reject a batch size below one."""
    with patch(
        "sys.argv",
        ["train.py", "--batch", "0"],
    ):
        with pytest.raises(SystemExit):
            train.parse_args()


def test_detect_rejects_invalid_confidence():
    """Detection should reject confidence outside 0 to 1."""
    with patch(
        "sys.argv",
        [
            "detect.py",
            "--weights", "yolo11n.pt",
            "--source", "test_images/test_scene.jpg",
            "--conf", "1.5",
        ],
    ):
        with pytest.raises(SystemExit):
            detect.parse_args()


def test_evaluate_rejects_invalid_split():
    """Evaluation should reject unsupported dataset splits."""
    with patch(
        "sys.argv",
        [
            "evaluate.py",
            "--weights", "yolo11n.pt",
            "--split", "training",
        ],
    ):
        with pytest.raises(SystemExit):
            evaluate.parse_args()
