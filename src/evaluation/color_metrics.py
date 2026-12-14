"""Colorization metrics

Every metric compares two RGB images in [0, 1] made with lab_to_rgb() from the SAME L
(the gray input): one with the model's ab, one with the real ab. The lightness is
identical, so every difference measured here comes from the colors.

  psnr          peak signal-to-noise ratio, in dB: pixel error on a log scale. Higher is better.
  ssim          structural similarity, up to 1: compares local brightness, contrast and
                structure, closer to what a person notices than pixel error. Higher is better.
  mae           mean absolute error per pixel and channel, on the 0..255 scale. Lower is better.
  colorfulness  Hasler & Süsstrunk (2003): how vivid the colors are (0 = gray). Not "higher is
                better": compare it with colorfulness_true, the score of the real photo.
"""

import warnings

import numpy as np
import torch
from skimage.metrics import structural_similarity

from src.data.color import lab_to_rgb

# Identical images have an error of 0 and an infinite PSNR. The test set has 4 grayscale photos
# whose real ab is 0, so the gray baseline would get infinity on them and the average would be
# infinity too. We cap PSNR at 60 dB (an error far too small to see).
MAX_PSNR = 60.0


def to_rgb(L, ab):
    """lab_to_rgb without the warning skimage prints when a predicted color can't be shown on screen."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Conversion from CIE-LAB")
        return lab_to_rgb(L.float(), ab.float())


def psnr(pred, true):
    """10 * log10(1 / mean squared error), for images in [0, 1]. Capped at MAX_PSNR."""
    mse = max(np.mean((pred - true) ** 2), 10 ** (-MAX_PSNR / 10))
    return float(10 * np.log10(1.0 / mse))


def colorfulness(rgb):
    """Hasler & Süsstrunk (2003). Two opponent color axes: red-green and yellow-blue.
    Vivid images vary a lot on them (std) and/or sit far from gray (mean)."""
    R, G, B = (rgb * 255).transpose(2, 0, 1)
    rg = R - G
    yb = 0.5 * (R + G) - B
    spread = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    offset = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(spread + 0.3 * offset)


def image_metrics(pred, true, only_psnr=False):
    """All metrics for one image pair. pred, true: [H, W, 3] numpy arrays in [0, 1]."""
    if only_psnr:
        return {"psnr": psnr(pred, true)}
    return {
        "psnr": psnr(pred, true),
        "ssim": float(structural_similarity(true, pred, channel_axis=2, data_range=1.0)),
        "mae": float(np.abs(pred - true).mean() * 255),
        "colorfulness": colorfulness(pred),
        "colorfulness_true": colorfulness(true),
    }


@torch.no_grad()
def evaluate_colorizer(colorize, loader, device, only_psnr=False):
    """Run a colorizer over a loader of (L, ab) batches and measure every image.

    colorize: any function L [B,1,H,W] -> ab [B,2,H,W] (scaled like ColorizationDataset).
              Our trained model is one (call model.eval() first); so are gray_colorize
              below and the Zhang et al. models. So one function measures all of them
              in exactly the same way, which is what makes the benchmark fair.
    Returns (summary, rows): summary = mean of every metric, rows = one dict per image, in loader order.
    """
    rows = []
    for L, ab in loader:
        pred = colorize(L.to(device)).float().cpu()
        for i in range(len(L)):
            rows.append(image_metrics(to_rgb(L[i], pred[i]), to_rgb(L[i], ab[i]), only_psnr))
    summary = {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
    return summary, rows


def gray_colorize(L):
    """The grayscale baseline: predict "no color" (ab = 0) everywhere. Any model must beat it."""
    return torch.zeros(L.shape[0], 2, *L.shape[2:], device=L.device)