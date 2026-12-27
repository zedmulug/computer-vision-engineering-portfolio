
import pytest
import torch

from model import FashionCNN
from predict import load_model, predict, CLASS_NAMES


def test_predict_returns_valid_class_and_confidence():
    model = FashionCNN()
    image = torch.randn(1, 28, 28)

    result = predict(model, image, torch.device("cpu"))

    assert result["predicted_class"] in CLASS_NAMES
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["probabilities"]) == 10


def test_probabilities_sum_to_one():
    model = FashionCNN()
    image = torch.randn(1, 28, 28)

    result = predict(model, image, torch.device("cpu"))

    assert sum(result["probabilities"]) == pytest.approx(1.0)


def test_load_model_from_checkpoint(tmp_path):
    model = FashionCNN()
    checkpoint = tmp_path / "test_model.pth"

    torch.save(model.state_dict(), checkpoint)

    loaded_model = load_model(
        checkpoint,
        torch.device("cpu"),
    )

    assert isinstance(loaded_model, FashionCNN)
    assert not loaded_model.training


def test_load_model_rejects_missing_checkpoint(tmp_path):
    checkpoint = tmp_path / "missing.pth"

    with pytest.raises(FileNotFoundError):
        load_model(checkpoint, torch.device("cpu"))
