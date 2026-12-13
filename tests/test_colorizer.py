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


def tiny_cfg(encoder="scratch_cnn"):
    from src.utils.config import load_config
    name = "color_scratch_unet" if encoder == "scratch_cnn" else "color_resnet50_unet"
    cfg = load_config(f"configs/{name}.yaml")
    cfg["model"]["encoder_checkpoint"] = None   # no Milestone 1 checkpoint needed in tests
    return cfg


@pytest.mark.parametrize("encoder", ["scratch_cnn", "resnet50"])
def test_colorizer_output_shape_and_range(encoder):
    from src.models.colorizer import build_colorizer
    model = build_colorizer(tiny_cfg(encoder), load_encoder_weights=False).eval()
    with torch.no_grad():
        ab = model(torch.rand(2, 1, 224, 224))
    assert ab.shape == (2, 2, 224, 224)
    assert ab.abs().max() <= 1


def test_colorizer_works_on_odd_image_sizes():
    from src.models.colorizer import build_colorizer
    model = build_colorizer(tiny_cfg(), load_encoder_weights=False).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 1, 200, 150)).shape == (1, 2, 200, 150)


def test_frozen_encoder_gets_no_gradients_and_stays_in_eval():
    from src.models.colorizer import build_colorizer
    model = build_colorizer(tiny_cfg(), load_encoder_weights=False)
    model.set_encoder_frozen(True)
    model.train()
    assert not model.encoder.training and model.decoder.training
    model(torch.rand(2, 1, 64, 64)).mean().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is not None for p in model.decoder_parameters())

    model.set_encoder_frozen(False)   # stage 2
    assert model.encoder.training
    assert all(p.requires_grad for p in model.encoder.parameters())


def test_build_colorizer_from_milestone1_checkpoint(tmp_path):
    from src.models.classifier import build_model
    from src.models.colorizer import build_colorizer, load_colorizer
    from src.utils.config import load_config

    # A fake Milestone 1 scratch checkpoint, saved like train_model() saves it.
    cls_cfg = load_config("configs/cls_scratch.yaml")
    classifier = build_model(cls_cfg)
    cls_path = tmp_path / "cls.pt"
    torch.save({"model_state": classifier.state_dict(), "config": cls_cfg}, cls_path)

    cfg = tiny_cfg()
    cfg["model"]["encoder_checkpoint"] = str(cls_path)
    model = build_colorizer(cfg)
    first = classifier.encoder.blocks[0][0].weight
    assert torch.equal(model.encoder.blocks[0][0].weight, first)   # Milestone 1 weights reused

    # Wrong normalization for that encoder -> clear error instead of silently bad inputs.
    cfg["data"]["normalization"] = "imagenet"
    with pytest.raises(ValueError, match="normalization"):
        build_colorizer(cfg)
    cfg["data"]["normalization"] = "cub"

    # A colorization checkpoint is enough to rebuild the model (no Milestone 1 file needed).
    color_path = tmp_path / "color.pt"
    torch.save({"model_state": model.state_dict(), "config": cfg}, color_path)
    cls_path.unlink()
    loaded, _ = load_colorizer(color_path, "cpu")
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model.eval()(x))
