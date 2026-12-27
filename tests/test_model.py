import torch

from src.model import PneumoniaCNN


def test_model_output_shape():
    model = PneumoniaCNN(num_classes=2)
    model.eval()

    sample = torch.randn(4, 1, 224, 224)

    with torch.no_grad():
        output = model(sample)

    assert output.shape == (4, 2)


def test_model_output_is_finite():
    model = PneumoniaCNN(num_classes=2)
    model.eval()

    sample = torch.randn(2, 1, 224, 224)

    with torch.no_grad():
        output = model(sample)

    assert torch.isfinite(output).all()


def test_model_parameter_count():
    model = PneumoniaCNN(num_classes=2)

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    assert total_params == 421954
