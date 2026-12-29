# Computer Vision & AI Engineering Portfolio

**Zerihun Mulugeta, MSc Computer Science**

Computer Science academic transitioning into applied Computer Vision and AI/ML Engineering, with practical experience building image-processing, machine-learning, deep-learning, and object-detection projects using Python.

I have an MSc in Computer Science and approximately 10 years of university teaching experience. I am developing practical engineering skills through hands-on projects involving computer vision, model training, evaluation, and API deployment.

**Career interest:** Remote Junior Computer Vision Engineer / Junior AI-ML Engineer opportunities that accept applicants based in Ethiopia.

**Contact:** [zerihun.mulugeta@wku.edu.et](mailto:zerihun.mulugeta@wku.edu.et)  
**GitHub:** [zedmulug](https://github.com/zedmulug)

---

## Technical Skills

| Area | Technologies and tools |
|---|---|
| Programming | Python |
| Data and numerical computing | NumPy |
| Machine learning | scikit-learn, feature engineering, model evaluation |
| Computer vision | OpenCV, image processing, object detection |
| Deep learning | PyTorch, neural networks, CNNs |
| Object detection | Ultralytics YOLO11 |
| API development | FastAPI, REST APIs |
| Testing and version control | pytest, Git, GitHub |

---

## Featured Projects

### 01. Python Image Dataset Analyzer
**Technologies:** Python, pathlib, file handling

A utility for organizing and analyzing image datasets.

[View project](week-01-python/01_image_dataset_analyzer/)

### 02. Image Dataset Machine Learning Analyzer
**Technologies:** Python, NumPy, scikit-learn, Random Forest

An image-analysis project exploring handcrafted image features and classical machine-learning classification.

[View project](week-02-ml-foundations/02_image_dataset_ml/)

### 03. OpenCV Image Processing Toolkit
**Technologies:** Python, OpenCV

An image-processing toolkit covering image loading, transformations, color spaces, thresholding, and filtering.

[View project](week-03-opencv/03_image_processing_toolkit/)

### 04. Fashion-MNIST Neural Network
**Technologies:** Python, PyTorch

A neural-network classification project demonstrating tensor operations, model construction, training, and evaluation.

[View project](week-04-pytorch/04_fashion_mnist_mlp/)

### 05. Fashion-MNIST CNN Classifier
**Technologies:** Python, PyTorch, CNN

A convolutional neural network for image classification using convolutional layers, pooling, and model evaluation.

[View project](week-05-cnn/05_fashion_mnist_cnn/)

### 06. Custom YOLO11 Cat and Dog Detector
**Technologies:** Python, Ultralytics YOLO11, FastAPI, pytest

A custom object-detection pipeline covering dataset preparation, transfer learning, training, evaluation, inference, and API deployment.

**Training configuration:**
- Model: YOLO11n
- Training: 30 epochs
- Image size: 640
- Hardware: NVIDIA Tesla T4 through Google Colab
- Dataset: 128 training, 16 validation, and 16 test images

**Held-out test results:**

| Metric | Result |
|---|---:|
| Precision | 38.45% |
| Recall | 77.92% |
| mAP@50 | 45.70% |
| mAP@50–95 | 29.76% |

**Deployment verification:**
- FastAPI application successfully served the custom model.
- Cat and dog image requests returned HTTP 200.
- JSON responses included predicted classes, confidence scores, and bounding-box coordinates.
- 10 automated tests passed.

**Limitations:** The dataset is small, and test performance shows a substantial generalization gap relative to validation performance. These results are preliminary and should not be interpreted as production-level accuracy.

[View project and technical documentation](week-06-yolo/06_custom_yolo_detector/)

---

## Engineering Practices

My projects emphasize:

- Reproducible training and evaluation workflows.
- Clear Python project organization.
- Dataset preparation and annotation management.
- Model performance measurement and error analysis.
- API development and inference testing.
- Automated testing with pytest.
- Version control and technical documentation.

Datasets, trained model checkpoints, and generated experiment outputs are excluded from Git where appropriate. Individual project documentation explains dataset sources and setup requirements.

---

## Repository Structure

```text
computer-vision-engineering-portfolio/
├── week-01-python/
├── week-02-ml-foundations/
├── week-03-opencv/
├── week-04-pytorch/
├── week-05-cnn/
├── week-06-yolo/
├── docs/
├── requirements.txt
└── README.md
```

Each project folder contains its implementation and project-specific documentation.

---

## Development Environment

The projects use Python and common computer-vision and machine-learning libraries.

To get started:

```bash
git clone https://github.com/zedmulug/computer-vision-engineering-portfolio.git

cd computer-vision-engineering-portfolio

python -m venv venv
```

Activate the environment on Windows Command Prompt:

```cmd
venv\Scripts\activate
```

Install the repository dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Some projects require additional datasets or model checkpoints. Refer to their individual README files for instructions.

---

## Professional Background

**MSc in Computer Science**

8+ years of university teaching experience.

Currently focused on applying computer science and machine-learning foundations to practical computer vision and AI engineering problems.

---

## Contact

**Zerihun Mulugeta**

Email: [zerihun.mulugeta@wku.edu.et](mailto:zerihun.mulugeta@wku.edu.et)

GitHub: [https://github.com/zedmulug](https://github.com/zedmulug)

Open to remote Junior Computer Vision Engineer and AI/ML Engineer opportunities that accept applicants based in Ethiopia.
