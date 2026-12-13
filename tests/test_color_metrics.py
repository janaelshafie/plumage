"""Colorization metrics (Milestone 2, Step 3); no dataset or checkpoint needed."""

import numpy as np
import pytest
import torch

from src.evaluation.color_metrics import (MAX_PSNR, colorfulness, evaluate_colorizer,
                                          gray_colorize, image_metrics, psnr)


def test_psnr_known_value():
    # error 0.1 everywhere -> MSE 0.01 -> 10 * log10(1 / 0.01) = 20 dB
    assert psnr(np.full((8, 8, 3), 0.1), np.zeros((8, 8, 3))) == pytest.approx(20.0)


def test_identical_images_are_perfect():
    image = np.random.default_rng(0).random((32, 32, 3))
    m = image_metrics(image, image)
    assert m["psnr"] == MAX_PSNR
    assert m["mae"] == 0
    assert m["ssim"] == pytest.approx(1.0)
    assert m["colorfulness"] == m["colorfulness_true"]


def test_colorfulness_of_gray_and_red():
    assert colorfulness(np.full((16, 16, 3), 0.4)) == pytest.approx(0.0)
    red = np.zeros((16, 16, 3))
    red[..., 0] = 1
    assert colorfulness(red) > 50


def test_gray_baseline_predicts_no_color():
    ab = gray_colorize(torch.rand(3, 1, 20, 24))
    assert ab.shape == (3, 2, 20, 24)
    assert ab.abs().max() == 0


def test_evaluate_colorizer_perfect_vs_gray():
    L = torch.rand(4, 1, 32, 32) * 0.8 + 0.1
    ab = (torch.rand(4, 2, 32, 32) - 0.5) * 0.4
    loader = [(L[:2], ab[:2]), (L[2:], ab[2:])]          # a list of batches works like a DataLoader

    answers = iter([ab[:2], ab[2:]])
    perfect, rows = evaluate_colorizer(lambda x: next(answers), loader, "cpu")
    gray, _ = evaluate_colorizer(gray_colorize, loader, "cpu")

    assert len(rows) == 4
    assert perfect["psnr"] == MAX_PSNR
    assert gray["psnr"] < perfect["psnr"]
    assert gray["colorfulness"] < gray["colorfulness_true"]