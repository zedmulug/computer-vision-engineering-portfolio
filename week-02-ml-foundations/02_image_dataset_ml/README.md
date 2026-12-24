# Project 02: Image Classification with Traditional Machine Learning

## Overview

This project implements an end-to-end image classification pipeline using handcrafted image features and a Random Forest classifier.

It demonstrates fundamental machine learning workflows for computer vision, including dataset scanning, feature extraction, data preparation, model training, evaluation, and automated testing.

## Technologies

- Python
- Pillow
- NumPy
- Pandas
- Scikit-learn
- Pytest

## Features

- Scans class-organized image datasets.
- Extracts seven numerical image features:
  - Mean RGB values
  - Standard deviation of RGB values
  - Image aspect ratio
- Constructs a structured feature table.
- Performs stratified train/test splitting.
- Trains a Random Forest classifier.
- Calculates accuracy, precision, recall, and F1-score.
- Generates a confusion matrix.
- Exports evaluation results as JSON.
- Includes automated unit and integration tests.

## Project Structure

```text
02_image_dataset_ml/
├── data/
│   └── pipeline_test/
├── reports/
│   └── evaluation_report.json
├── tests/
│   └── test_main.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Organize the dataset into class-specific folders:

```text
dataset/
├── cats/
│   ├── image1.jpg
│   └── image2.jpg
└── dogs/
    ├── image1.jpg
    └── image2.jpg
```

Run the pipeline:

```bash
python main.py --dataset ./dataset --output ./reports
```

## Testing

Run the automated tests:

```bash
python -m pytest -v
```

**Current test result:** 11 tests passed.

## Experimental Validation

A synthetic two-class dataset containing 40 generated images was used to validate the complete pipeline.

| Metric          | Result |
| --------------- | -----: |
| Total images    |     40 |
| Training images |     32 |
| Testing images  |      8 |
| Test accuracy   |   100% |

The perfect accuracy is expected because the synthetic classes have deliberately distinct color distributions.

These results validate software execution, not real-world classification performance.

## Limitations

- Uses handcrafted color and aspect-ratio features rather than learned visual representations.
- Does not capture complex spatial patterns or semantic image content.
- Synthetic validation data is not representative of real-world images.
- Performance must be evaluated on a sufficiently large, representative real-world dataset.

## Future Improvements

- Evaluate on a public real-world image dataset.
- Compare Random Forest with other traditional classifiers.
- Add feature visualization and confusion-matrix plotting.
- Compare handcrafted features with CNN-based features.
- Add model serialization and image prediction.

## Author

Computer Vision and Machine Learning Portfolio Project.
