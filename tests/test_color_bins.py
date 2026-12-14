"""Colorization as classification over color bins (Step 3, second experiment); no dataset download."""

import numpy as np
import torch

from src.data.color_bins import annealed_mean, load_bins, rebalance_weights, soft_encode


def test_committed_bins_and_weights():
    centers, weights = load_bins()
    assert centers.shape == (len(weights), 2)
    assert (centers % 10 == 0).all()                       # centers on the 10×10 grid
    gray = ((centers == 0).all(dim=1)).nonzero().item()
    assert weights[gray] < 1 < weights.max()               # the most common color (gray) counts less


def test_rebalance_weights_average_one_and_favor_rare_bins():
    centers = np.array([[0, 0], [50, 50], [-50, 50]], dtype=np.float32)
    prior = np.array([0.8, 0.15, 0.05])
    weights = rebalance_weights(prior, centers)
    assert np.isclose((prior * weights).sum(), 1)
    assert weights[0] < weights[1] < weights[2]


def test_soft_encode_sums_to_one_and_peaks_at_the_nearest_bin():
    centers, _ = load_bins()
    ab = torch.tensor([31.0, 58.0]).view(1, 2, 1, 1) / 128
    target = soft_encode(ab, centers)
    assert target.shape == (1, len(centers), 1, 1)
    assert torch.isclose(target.sum(), torch.tensor(1.0))
    assert (target > 0).sum() == 5                         # spread over the 5 nearest bins
    assert centers[target.flatten().argmax()].tolist() == [30, 60]


def test_annealed_mean_of_a_confident_prediction_is_its_bin():
    centers, _ = load_bins()
    logits = torch.full((1, len(centers), 1, 1), -20.0)
    logits[0, 7] = 20.0
    assert torch.allclose(annealed_mean(logits, centers).flatten() * 128, centers[7])


def test_lower_temperature_gives_bolder_colors():
    centers = torch.tensor([[0.0, 0.0], [60.0, 60.0]])
    logits = torch.tensor([0.0, 0.5]).view(1, 2, 1, 1)        # unsure, slightly prefers the bright bin
    plain = annealed_mean(logits, centers, temperature=1.0).abs().sum()
    sharp = annealed_mean(logits, centers, temperature=0.38).abs().sum()
    assert sharp > plain


def test_bins_colorizer_shapes_and_loss_backward():
    from src.models.colorizer import build_colorizer
    from src.training.tasks import ColorBinsTask
    from src.utils.config import load_config

    cfg = load_config("configs/color_resnet50_imagenet_bins.yaml")
    cfg["model"]["encoder"] = "scratch_cnn"                  # small and fast for the test
    cfg["data"]["normalization"] = "cub"
    model = build_colorizer(cfg, load_encoder_weights=False)
    L = torch.rand(2, 1, 64, 64)
    ab = (torch.rand(2, 2, 64, 64) - 0.5) * 0.6

    n_bins = len(model.centers)
    assert model.bin_logits(L).shape == (2, n_bins, 16, 16)  # 1/4 resolution
    assert model(L).shape == (2, 2, 64, 64)                  # ab, like the L1 models
    assert model.eval()(torch.rand(1, 1, 50, 70)).shape == (1, 2, 50, 70)

    model.train()
    loss, sums, n = ColorBinsTask().compute_loss(model, (L, ab), torch.device("cpu"))
    loss.backward()
    assert n == 2 and set(sums) == {"loss", "l1"} and torch.isfinite(loss)
    assert model.head.weight.grad is not None
