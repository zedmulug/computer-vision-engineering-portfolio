
"""Run inference on a Fashion-MNIST test sample.

Example:
    python predict.py --index 25
"""

import argparse
from pathlib import Path

import torch
from torchvision import datasets, transforms

from model import FashionMLP


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def load_model(weights_path: Path, device: torch.device) -> FashionMLP:
    """Load a trained Fashion-MNIST model from a checkpoint."""
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {weights_path}"
        )

    if not weights_path.is_file():
        raise ValueError(
            f"Checkpoint path is not a file: {weights_path}"
        )

    model = FashionMLP(num_classes=len(CLASS_NAMES)).to(device)

    state = torch.load(
        weights_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    return model


def predict(model, image: torch.Tensor, device: torch.device) -> dict:
    """Predict the class and confidence for one image."""
    model.eval()

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image)
        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_index = probabilities.max(dim=1)

    predicted_index = predicted_index.item()

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "predicted_index": predicted_index,
        "confidence": confidence.item(),
        "probabilities": probabilities.squeeze(0).cpu().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("fashion_mlp.pth"),
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Index of the Fashion-MNIST test image.",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
    )

    args = parser.parse_args()

    if args.index < 0:
        parser.error("--index cannot be negative")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load the test dataset.
    dataset = datasets.FashionMNIST(
        root=args.data_dir,
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )

    if args.index >= len(dataset):
        parser.error(
            f"--index must be between 0 and {len(dataset) - 1}"
        )

    # Load the trained model.
    model = load_model(args.weights, device)

    # Retrieve one test image.
    image, actual_label = dataset[args.index]

    # Run inference.
    result = predict(model, image, device)

    actual_class = CLASS_NAMES[actual_label]

    print("\nFashion-MNIST Prediction")
    print("-" * 35)
    print("Image index:       ", args.index)
    print("Predicted class:   ", result["predicted_class"])
    print("Actual class:      ", actual_class)
    print(
        "Confidence:        ",
        f"{result['confidence'] * 100:.2f}%"
    )

    if result["predicted_index"] == actual_label:
        print("Result:             CORRECT")
    else:
        print("Result:             INCORRECT")

    print("\nClass probabilities:")

    for class_name, probability in zip(
        CLASS_NAMES,
        result["probabilities"],
    ):
        print(f"{class_name:15s}: {probability * 100:6.2f}%")


if __name__ == "__main__":
    main()
