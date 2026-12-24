
from pathlib import Path

import cv2
import numpy as np
import pytest

from main import (
    load_image,
    resize_image,
    detect_contours,
    process_image,
)


@pytest.fixture
def sample_image(tmp_path):
    """Create a synthetic image containing two white rectangles."""
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    cv2.rectangle(image, (30, 30), (100, 100), (255, 255, 255), -1)
    cv2.rectangle(image, (150, 50), (250, 150), (255, 255, 255), -1)

    image_path = tmp_path / "sample.png"
    cv2.imwrite(str(image_path), image)

    return image_path


def test_load_image(sample_image):
    image = load_image(sample_image)

    assert image is not None
    assert image.shape == (200, 300, 3)


def test_load_image_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_load_image_unsupported_format(tmp_path):
    file_path = tmp_path / "image.txt"
    file_path.write_text("not an image")

    with pytest.raises(ValueError):
        load_image(file_path)


def test_resize_image(sample_image):
    image = cv2.imread(str(sample_image))
    resized = resize_image(image, 0.5)

    assert resized.shape == (100, 150, 3)


def test_resize_image_invalid_scale(sample_image):
    image = cv2.imread(str(sample_image))

    with pytest.raises(ValueError):
        resize_image(image, 0)


def test_detect_contours(sample_image):
    image = cv2.imread(str(sample_image))

    contours, measurements = detect_contours(image)

    assert len(contours) == 2
    assert len(measurements) == 2

    for item in measurements:
        assert item["area"] > 0
        assert item["width"] > 0
        assert item["height"] > 0


def test_process_image(sample_image, tmp_path):
    output_dir = tmp_path / "outputs"

    report = process_image(sample_image, output_dir)

    assert report["width"] == 300
    assert report["height"] == 200
    assert report["total_contours"] == 2

    expected_files = [
        "grayscale.png",
        "hsv.png",
        "resized.png",
        "rotated.png",
        "flipped.png",
        "gaussian_blur.png",
        "median_blur.png",
        "binary.png",
        "edges.png",
        "contours.png",
        "analysis_report.txt",
    ]

    for filename in expected_files:
        assert (output_dir / filename).exists()
