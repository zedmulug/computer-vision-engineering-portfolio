# Fashion-MNIST Classification with a Convolutional Neural Network

## Overview

This project implements and evaluates a Convolutional Neural Network (CNN) for classifying images from the Fashion-MNIST dataset.

The goal is to build a reproducible PyTorch training pipeline, evaluate model performance, and support inference using a saved model checkpoint.

## Model Architecture

The CNN accepts grayscale images with dimensions of 28 × 28 pixels.

Architecture:

1. Convolutional layer: 1 → 16 channels, 3 × 3 kernel
2. ReLU activation
3. 2 × 2 max pooling
4. Convolutional layer: 16 → 32 channels, 3 × 3 kernel
5. ReLU activation
6. 2 × 2 max pooling
7. Flatten layer
8. Fully connected layer: 1568 → 128
9. ReLU activation
10. Output layer: 128 → 10 classes

The model outputs raw class scores (logits), which are used with CrossEntropyLoss during training.

## Dataset

- Dataset: Fashion-MNIST
- Training images: 60,000
- Test images: 10,000
- Image dimensions: 28 × 28
- Channels: 1 (grayscale)
- Number of classes: 10

The training dataset is divided into:

- Training set: 54,000 images (90%)
- Validation set: 6,000 images (10%)

The separate 10,000-image test set is used for final evaluation.

## Training Configuration

| Parameter     |            Value |
| ------------- | ---------------: |
| Framework     |          PyTorch |
| Device        |              CPU |
| Epochs        |                5 |
| Batch size    |               64 |
| Optimizer     |             Adam |
| Learning rate |            0.001 |
| Loss function | CrossEntropyLoss |
| Random seed   |               42 |

The best model checkpoint is selected based on validation loss.

## Training Results

| Epoch | Training Loss | Validation Loss | Validation Accuracy |
| ----- | ------------: | --------------: | ------------------: |
| 1     |        0.5370 |          0.3762 |              86.52% |
| 2     |        0.3429 |          0.3232 |              88.35% |
| 3     |        0.2946 |          0.2974 |              88.95% |
| 4     |        0.2639 |          0.2750 |              89.82% |
| 5     |        0.2409 |          0.2549 |              90.58% |

### Final Test Performance

| Metric        |     Result |
| ------------- | ---------: |
| Test loss     |     0.2716 |
| Test accuracy | **89.89%** |

## Inference Example

The project includes `predict.py` for making predictions using a trained checkpoint.

Example command:

```bash
python predict.py --index 0
```

Observed prediction:

- Image index: 0
- Predicted class: Ankle boot
- Actual class: Ankle boot
- Confidence: 99.83%
- Result: Correct

The confidence value is the model's softmax probability, not a guarantee of prediction reliability.

## Installation

Install the project dependencies in your Python environment:

```bash
pip install torch torchvision pytest
```

## Training

Run the training pipeline:

```bash
python train.py --epochs 5 --batch-size 64 --learning-rate 0.001 --data-dir ./data
```

The dataset is downloaded automatically if it is not already available.

The best validation checkpoint is saved as:

```text
fashion_cnn.pth
```

## Prediction

Run inference on a test image:

```bash
python predict.py --index 0
```

Specify a different checkpoint or dataset directory when needed:

```bash
python predict.py --weights fashion_cnn.pth --index 10 --data-dir ./data
```

## Testing

Run the automated test suite:

```bash
python -m pytest tests -v
```

The tests cover:

- CNN output dimensions
- Trainable model parameters
- Invalid input dimensions
- Invalid image shapes
- Invalid class counts
- Prediction output and confidence
- Probability normalization
- Checkpoint loading
- Missing checkpoint handling

## Comparison with the MLP Baseline

The previous project implemented a fully connected neural network (MLP) for Fashion-MNIST classification.

| Model           | Test Accuracy |
| --------------- | ------------: |
| Project 04: MLP |        87.30% |
| Project 05: CNN |    **89.89%** |

The CNN improved test accuracy by 2.59 percentage points.

This comparison demonstrates the benefit of convolutional layers for extracting spatial features from image data.

## Limitations

- Training was performed on CPU, so training time can be relatively long.
- The model uses a relatively simple CNN architecture.
- Evaluation is limited to the Fashion-MNIST dataset.
- The model has not been evaluated on real-world clothing images.
- Softmax confidence scores are not necessarily calibrated.

## Future Improvements

- Add data augmentation.
- Experiment with deeper CNN architectures.
- Tune learning rate, batch size, and optimizer settings.
- Add confusion matrix and per-class performance analysis.
- Evaluate model performance on additional image datasets.
- Experiment with GPU-based training.

## Reproducibility

The training pipeline uses a fixed random seed to improve reproducibility.

Downloaded datasets and generated model checkpoints are kept outside version control. Run the training command to generate the checkpoint locally.

## Author

Computer Vision and AI/ML Engineering Portfolio Project.
