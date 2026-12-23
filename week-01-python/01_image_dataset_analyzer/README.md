# Python Image Dataset Analyzer

A Python command-line tool for analyzing and validating image datasets organized into category directories.

## Overview

The Python Image Dataset Analyzer scans image datasets, calculates useful dataset statistics, validates image files, and generates structured JSON reports.

This project demonstrates practical Python programming, file-system operations, image processing, data validation, command-line development, and automated testing.

Developed as part of a Computer Vision Engineering portfolio.

## Features

- Recursive image discovery inside category directories
- Support for JPEG, PNG, BMP, TIFF, and WebP formats
- Automatic category and image counting
- Category percentage distribution
- Image format statistics
- Total dataset size calculation
- Empty-category detection
- Image integrity validation using Pillow
- Identification of invalid or corrupted image files
- JSON report export
- Automated testing using pytest

## Project Structure

```text
01_image_dataset_analyzer/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── tests/
│   └── test_main.py
├── test_images/
└── reports/
```

## Requirements

- Python 3.10 or newer
- pip

## Installation

Clone the repository and navigate to the project directory.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Analyze an image dataset:

```bash
python main.py --root test_images
```

Generate a JSON report:

```bash
python main.py --root test_images --output reports/dataset_report.json
```

The analyzer displays dataset statistics in the terminal and optionally saves the results as a JSON file.

## Dataset Organization

The dataset should contain one directory per category. Images can also be stored in nested subdirectories.

Example:

```text
dataset/
├── cats/
│   ├── image1.jpg
│   ├── image2.png
│   └── train/
│       └── image3.jpg
├── dogs/
│   └── image1.jpg
└── birds/
    └── image1.jpeg
```

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

**Current test results: 15 tests passed.**

The tests cover:

- Dataset scanning and recursive discovery
- Image extension filtering
- Uppercase image extensions
- Invalid directory handling
- Empty datasets and categories
- Category percentage calculations
- Image format statistics
- Dataset size calculations
- Valid and invalid image detection
- Mixed valid and invalid image datasets

## Technical Stack

- **Python** — application development
- **pathlib** — file-system operations
- **argparse** — command-line interface
- **collections.Counter** — image format statistics
- **Pillow** — image validation
- **JSON** — structured report generation
- **pytest** — automated testing

## Current Limitations

- The analyzer assumes the first directory level represents dataset categories.
- Image discovery is based on file extensions; files with unsupported extensions are ignored.
- Dataset size includes discovered files even when their image content is invalid.
- Image dimensions and channel statistics are not yet included.

## Future Improvements

- Image width, height, and channel statistics
- Class imbalance analysis and warnings
- CSV report export
- Dataset visualization
- Image duplicate detection
- More detailed image-quality checks

## Project Status

**Core implementation completed.**

The project includes image discovery, dataset statistics, image integrity validation, JSON report generation, and 15 passing automated tests.

Further improvements are planned as part of the Computer Vision Engineering portfolio.
