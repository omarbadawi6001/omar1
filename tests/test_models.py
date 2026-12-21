import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import build_model


@pytest.mark.parametrize("model_name", ["resnet18", "simplecnn"])
def test_model_outputs_ten_cifar_classes(model_name):
    model = build_model(model_name)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 3, 32, 32))
    assert output.shape == (2, 10)


def test_resnet_dropout_head_is_configurable():
    model = build_model("resnet18", dropout=0.3)
    assert isinstance(model.dropout, torch.nn.Dropout)
    assert model.dropout.p == pytest.approx(0.3)
