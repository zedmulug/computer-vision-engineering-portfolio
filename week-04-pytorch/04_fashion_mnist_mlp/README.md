# Project 04 — Fashion-MNIST MLP Classifier

## Overview

A PyTorch-based multilayer perceptron (MLP) that classifies 28 × 28 grayscale clothing images into ten Fashion-MNIST categories.

This project demonstrates an end-to-end image classification workflow, including dataset preparation, neural network implementation, model training, validation, evaluation, checkpoint saving, and single-image inference.

## Project Features

- Fully connected neural network implemented with PyTorch.
- Fashion-MNIST dataset loading and preprocessing.
- Reproducible training using a fixed random seed.
- Training and validation split.
- Adam optimizer and cross-entropy loss.
- Validation loss and accuracy tracking.
- Final evaluation on the official test dataset.
- Model checkpoint saving and loading.
- Prediction with class probabilities and confidence.
- Automated tests using pytest.

## Model Architecture

The model accepts grayscale images with dimensions 28 × 28.

| Layer           | Configuration           |
| --------------- | ----------------------- |
| Input           | 28 × 28 grayscale image |
| Flatten         | 784 features            |
| Fully connected | 784 → 128               |
| Activation      | ReLU                    |
| Fully connected | 128 → 64                |
| Activation      | ReLU                    |
| Output          | 64 → 10 classes         |

The model returns raw logits. Softmax is applied during inference to calculate class probabilities.

## Dataset

**Fashion-MNIST**

- Training dataset: 60,000 images.
- Test dataset: 10,000 images.
- Image dimensions: 28 × 28 pixels.
- Number of classes: 10.
- Input preprocessing: conversion to PyTorch tensors.

The training dataset is divided into:

- 54,000 training images.
- 6,000 validation images.

The official test dataset remains separate and is used for final evaluation.

## Training Configuration

| Parameter     | Value                 |
| ------------- | --------------------- |
| Framework     | PyTorch               |
| Model         | Multilayer Perceptron |
| Optimizer     | Adam                  |
| Learning rate | 0.001                 |
| Loss function | CrossEntropyLoss      |
| Batch size    | 64                    |
| Epochs        | 5                     |
| Random seed   | 42                    |
| Device        | CPU                   |

## Experimental Results

Results from a completed five-epoch training run:

| Epoch | Training loss | Validation loss | Validation accuracy |
| ----- | ------------: | --------------: | ------------------: |
| 1     |        0.5685 |          0.4376 |              84.50% |
| 2     |        0.4038 |          0.3989 |              85.38% |
| 3     |        0.3574 |          0.3945 |              85.52% |
| 4     |        0.3321 |          0.3471 |              87.38% |
| 5     |        0.3143 |          0.3319 |              88.07% |

### Final Test Performance

- Test loss: **0.3553**
- Test accuracy: **87.30%**

These results represent one baseline experiment, not a benchmark or a guarantee of performance on other datasets.

## Inference Example

A test image was classified successfully:

| Metric          | Result     |
| --------------- | ---------- |
| Image index     | 0          |
| Predicted class | Ankle boot |
| Actual class    | Ankle boot |
| Confidence      | 97.18%     |
| Prediction      | Correct    |

The prediction script also displays probabilities for all ten categories.

Note: Model confidence is not necessarily a calibrated measure of prediction reliability.

## Installation

Install the dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Ensure the project virtual environment is activated before running the commands.

## Usage

### Train the model

From this project directory:

```bash
python train.py --epochs 5
```

Additional options:

```bash
python train.py --epochs 10 --batch-size 64 --learning-rate 0.001 --seed 42
```

### Run inference

```bash
python predict.py --weights fashion_mlp.pth --index 0
```

Try another test image:

```bash
python predict.py --weights fashion_mlp.pth --index 100
```

The Fashion-MNIST dataset is downloaded automatically when it is not already available locally.

### Run automated tests

```bash
python -m pytest tests -v
```

**Test result:** 9 tests passed.

The tests cover model architecture, input validation, prediction output, probability validity, checkpoint loading, and missing checkpoint handling.

## Project Structure

```text
04_fashion_mnist_mlp/
│
├── model.py
├── train.py
├── predict.py
├── README.md
├── fashion_mlp.pth
│
└── tests/
    ├── test_model.py
    └── test_predict.py
```

The dataset and generated files should be excluded from version control where appropriate.

## Limitations

- The MLP uses fully connected layers rather than convolutional layers.
- It does not explicitly exploit spatial relationships between image pixels.
- Training was performed on CPU.
- The experiment uses five epochs and a single baseline architecture.
- Confidence scores are not calibrated.
- Further experiments are needed before drawing conclusions about generalization.

## Future Improvements

- Implement a CNN-based Fashion-MNIST classifier.
- Compare MLP and CNN performance.
- Add a confusion matrix and per-class precision, recall, and F1-score.
- Visualize training and validation curves.
- Perform hyperparameter tuning using validation data.
- Add support for predicting external clothing images.

## Skills Demonstrated

Python · PyTorch · Deep Learning · Neural Networks · Image Classification · Dataset Preparation · Model Training · Model Evaluation · Inference · Unit Testing · Git
