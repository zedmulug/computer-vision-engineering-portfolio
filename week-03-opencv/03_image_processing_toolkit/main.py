
"""A practical OpenCV image-processing and analysis toolkit.

Usage:
    python main.py --image path/to/image.jpg --output-dir outputs
"""

from argparse import ArgumentParser
from pathlib import Path

import cv2


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def load_image(image_path: Path):
    """Load an image and validate its existence and format."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    if not image_path.is_file():
        raise ValueError(f"Image path is not a file: {image_path}")

    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {image_path.suffix}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"OpenCV could not decode image: {image_path}")

    return image


def resize_image(image, scale: float = 0.5):
    """Resize an image using a scale factor."""
    if scale <= 0:
        raise ValueError("Scale must be greater than zero.")

    height, width = image.shape[:2]
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def detect_contours(image):
    """Detect external contours and measure their bounding rectangles."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred, 127, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    measurements = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area <= 0:
            continue

        x, y, width, height = cv2.boundingRect(contour)

        measurements.append({
            "area": float(area),
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
        })

    return contours, measurements


def process_image(image_path: Path, output_dir: Path) -> dict:
    """Apply image-processing operations and save their results."""
    image = load_image(image_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    height, width = image.shape[:2]

    print(f"Dimensions: {width}x{height}")
    print(f"Data type: {image.dtype}")
    print(f"Pixel range: {image.min()}..{image.max()}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    resized = resize_image(image, 0.5)
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    flipped = cv2.flip(image, 1)

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    median = cv2.medianBlur(image, 5)

    _, binary = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY
    )

    edges = cv2.Canny(gray, 100, 200)

    contours, measurements = detect_contours(image)

    contour_image = image.copy()
    cv2.drawContours(
        contour_image,
        contours,
        -1,
        (0, 255, 0),
        2,
    )

    outputs = {
        "grayscale.png": gray,
        "hsv.png": hsv,
        "resized.png": resized,
        "rotated.png": rotated,
        "flipped.png": flipped,
        "gaussian_blur.png": blurred,
        "median_blur.png": median,
        "binary.png": binary,
        "edges.png": edges,
        "contours.png": contour_image,
    }

    for filename, result in outputs.items():
        destination = output_dir / filename

        if not cv2.imwrite(str(destination), result):
            raise OSError(f"Could not save image: {destination}")

        print(f"Saved: {destination}")

    report = {
        "input_image": str(image_path),
        "width": width,
        "height": height,
        "total_contours": len(contours),
        "objects": measurements,
    }

    report_path = output_dir / "analysis_report.txt"

    with report_path.open("w", encoding="utf-8") as file:
        file.write("IMAGE ANALYSIS REPORT\n")
        file.write("=====================\n")
        file.write(f"Image: {image_path}\n")
        file.write(f"Dimensions: {width}x{height}\n")
        file.write(f"Contours detected: {len(contours)}\n\n")

        for index, item in enumerate(measurements, start=1):
            file.write(f"Object {index}: {item}\n")

    print(f"Saved: {report_path}")
    print(f"Contours detected: {len(contours)}")

    return report


def main():
    parser = ArgumentParser(description=__doc__)

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the input image.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for processed images and reports.",
    )

    args = parser.parse_args()

    try:
        process_image(args.image, args.output_dir)
    except (FileNotFoundError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
