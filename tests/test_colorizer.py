"""Colorization model and training (Milestone 2, Step 2); no dataset download."""

import pytest
import torch

from src.models.encoders import build_encoder


@pytest.mark.parametrize("name", ["scratch_cnn", "resnet50"])
def test_forward_skips_sizes(name):
    encoder = build_encoder(name, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        skips = encoder.forward_skips(x)
        features = encoder.forward_features(x)
    sizes = [s.shape[-1] for s in skips]
    channels = [s.shape[1] for s in skips]
    assert sizes == [112, 56, 28, 14, 7]
    assert channels == encoder.skip_channels
    assert torch.allclose(skips[-1], features)   # the deepest skip is the usual feature map
