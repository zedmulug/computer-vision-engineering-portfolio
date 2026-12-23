# Computer Vision Engineering Portfolio

A practical portfolio covering Python programming, mathematical foundations for machine learning, OpenCV, PyTorch, convolutional neural networks, and YOLO object detection.

> **Status:** Source-code starter portfolio. Run each project in your own environment, verify its outputs, and replace all result placeholders with your measured results before presenting it to employers.

## Projects

| Project                             | Skills demonstrated                                           | Entry point                                          |
| ----------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------- |
| 01. Python Image Dataset Analyzer   | Python, pathlib, functions, dictionaries, file handling       | `week-01-python/01_image_dataset_analyzer/main.py`   |
| 02. Image Dataset ML Analyzer       | NumPy, image statistics, scikit-learn, train/test split       | `week-02-ml-foundations/02_image_dataset_ml/main.py` |
| 03. OpenCV Image Processing Toolkit | Image I/O, color spaces, transforms, thresholding, filtering  | `week-03-opencv/03_image_processing_toolkit/main.py` |
| 04. Fashion-MNIST Neural Network    | PyTorch tensors, datasets, training loops, evaluation         | `week-04-pytorch/04_fashion_mnist_mlp/train.py`      |
| 05. Fashion-MNIST CNN Classifier    | Conv2D, pooling, feature maps, CNN training                   | `week-05-cnn/05_fashion_mnist_cnn/train.py`          |
| 06. Custom YOLO Object Detector     | Dataset annotation, YOLO training, evaluation, inference, API | `week-06-yolo/06_custom_yolo_detector/`              |

## Course map: Days 1–42

- **Week 1 (Days 1–7):** Python fundamentals, collections, functions, OOP, NumPy, dataset organizer.
- **Week 2 (Days 8–14):** Linear algebra, image matrices, statistics, probability, gradients, ML fundamentals, dataset analyzer/classifier.
- **Week 3 (Days 15–21):** OpenCV image loading, properties, resizing, cropping, rotation, color spaces, thresholding, filtering, toolkit.
- **Week 4 (Days 22–28):** Deep-learning concepts, neural networks, PyTorch, tensors, model construction, training, Fashion-MNIST MLP.
- **Week 5 (Days 29–35):** CNNs, convolution, feature maps, CNN classifier, evaluation, transfer learning concepts, CNN project.
- **Week 6 (Days 36–42):** Detection fundamentals, YOLO, annotation, training, metrics, inference/deployment, custom detector project.

## Repository structure

```text
computer-vision-engineering-portfolio/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── COURSE_MAP.md
│   └── PORTFOLIO_CHECKLIST.md
├── week-01-python/
├── week-02-ml-foundations/
├── week-03-opencv/
├── week-04-pytorch/
├── week-05-cnn/
└── week-06-yolo/
```

## Environment setup

Python 3.10 or 3.11 is a sensible starting point for broad compatibility with common computer-vision packages. Create a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the common dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch installation can vary by operating system and accelerator. If the PyTorch install in `requirements.txt` does not match your machine, follow the official selector at https://pytorch.org/get-started/locally/. A CPU-only setup is sufficient to learn and run small experiments; Google Colab can be used for heavier training.

## Dataset policy

Datasets are not bundled in this repository. Each project explains how to obtain or provide its data. Do not commit private data, huge datasets, virtual environments, caches, or model checkpoints unless there is a clear reason and the repository's size limits allow it.

## Results and reproducibility

For each project, record:

- Python and library versions.
- Dataset and split used.
- Command used to run the experiment.
- Hardware used (CPU/GPU).
- Measured metrics and evaluation method.
- Limitations and next steps.

Do not copy example metrics from tutorials as if they were your own results.

## Portfolio status

- [ ] Run and verify each project locally.
- [ ] Add genuine screenshots to each project's `assets/` folder.
- [ ] Replace result placeholders with measured results.
- [ ] Review code, paths, and error handling.
- [ ] Add your GitHub profile and contact details.
- [ ] Pin the strongest finished repositories/projects on GitHub.

## Author

Add your name, GitHub profile, and professional contact details here when you are ready to publish.
