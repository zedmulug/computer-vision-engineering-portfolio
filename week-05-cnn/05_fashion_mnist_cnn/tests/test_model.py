
import pytest
import torch

from model import FashionCNN


def test_model_output_shape():
    model = FashionCNN(num_classes=10)
    images = torch.randn(8, 1, 28, 28)

    outputs = model(images)

    assert outputs.shape == (8, 10)


def test_model_has_trainable_parameters():
    model = FashionCNN()

    parameters = list(model.parameters())

    assert len(parameters) > 0
    assert all(parameter.requires_grad for parameter in parameters)


def test_model_rejects_invalid_dimensions():
    model = FashionCNN()
    images = torch.randn(8, 28, 28)

    with pytest.raises(ValueError):
        model(images)


def test_model_rejects_invalid_image_shape():
    model = FashionCNN()
    images = torch.randn(8, 3, 28, 28)

    with pytest.raises(ValueError):
        model(images)


def test_model_rejects_invalid_class_count():
    with pytest.raises(ValueError):
        FashionCNN(num_classes=1)
