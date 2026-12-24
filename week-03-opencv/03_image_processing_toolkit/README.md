# Project 03: Image Processing and Computer Vision Toolkit

A Python-based image-processing toolkit built with OpenCV. This project demonstrates practical computer vision operations, image transformations, edge detection, contour extraction, and basic object measurements.

## 1. Project Overview

This project implements a reusable image-processing pipeline that accepts an input image, applies multiple computer vision operations, saves the resulting images, and generates an analysis report.

It is part of a professional Computer Vision Engineering portfolio.

## 2. Features

- Image loading and input validation
- Image metadata inspection
- Grayscale and HSV color-space conversion
- Image resizing
- Image rotation and horizontal flipping
- Gaussian and median filtering
- Binary thresholding
- Canny edge detection
- External contour detection
- Basic object measurements using bounding rectangles and contour area
- Automated tests using pytest

## 3. Project Structure

```text
03_image_processing_toolkit/
│
├── main.py
├── README.md
├── requirements.txt
├── tests/
│   └── test_main.py
└── outputs/
    ├── grayscale.png
    ├── hsv.png
    ├── resized.png
    ├── rotated.png
    ├── flipped.png
    ├── gaussian_blur.png
    ├── median_blur.png
    ├── binary.png
    ├── edges.png
    ├── contours.png
    └── analysis_report.txt
```

The outputs directory is generated when the pipeline runs.

## 4. Technologies

- Python
- OpenCV
- NumPy
- pytest

## 5. Installation

Clone the repository and navigate to this project directory.

Create and activate a virtual environment if you do not already have one:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## 6. Usage

Run the processing pipeline:

```powershell
python main.py --image path/to/image.jpg --output-dir outputs
```

For example:

```powershell
python main.py --image sample.jpg --output-dir outputs
```

The pipeline saves processed images and an analysis report in the output directory.

## 7. Running Tests

Execute:

```powershell
python -m pytest tests -v
```

The test suite validates image loading, resizing, invalid input handling, contour detection, and end-to-end processing.

## 8. Technical Approach

The pipeline follows these stages:

1. Load and validate the input image.
2. Extract image dimensions and pixel information.
3. Generate grayscale and HSV representations.
4. Apply geometric transformations.
5. Apply smoothing filters.
6. Perform binary thresholding and edge detection.
7. Extract external contours.
8. Calculate contour areas and bounding rectangles.
9. Save processed images and the analysis report.

## 9. Limitations

- Contour detection uses a fixed binary threshold.
- Object measurements are pixel-based, not physical measurements.
- Overlapping objects may be detected as a single contour.
- The pipeline processes one image at a time.
- No machine-learning-based object recognition is implemented.

## 10. Future Improvements

- Configurable thresholding methods.
- HSV-based color segmentation.
- Morphological image processing.
- Object counting and classification.
- Video-processing support.
- Performance benchmarking.

## 11. Testing and Reproducibility

The automated tests generate synthetic images, avoiding dependence on external datasets.

The current test suite contains seven tests covering the core functionality and pipeline outputs.

---

**Portfolio Project 03 — Computer Vision Engineering**