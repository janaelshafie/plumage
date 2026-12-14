"""Colorization figures."""

import os
import warnings

import matplotlib.pyplot as plt

from src.data.color import lab_to_rgb


def save_color_grid(L, pred_ab, true_ab, path, title=None, row_labels=None):
    """One row per image: gray input | model's colors | real colors.

    L: [B, 1, H, W], pred_ab / true_ab: [B, 2, H, W], scaled like ColorizationDataset.
    row_labels: optional text shown left of each row (e.g. species and PSNR).
    """
    # lab2rgb warns when a predicted color is outside what a screen can show and clips it;
    # that is expected for model outputs, so the warning is not printed every epoch.
    n = len(L)
    width = 7.5 + (2 if row_labels else 0)   # room for the labels
    fig, axes = plt.subplots(n, 3, figsize=(width, 2.5 * n), squeeze=False)
    for i in range(n):
        gray = L[i, 0].float().cpu().numpy()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Conversion from CIE-LAB")
            panels = [(gray, "gray input"),
                      (lab_to_rgb(L[i].float(), pred_ab[i].float()), "ours"),
                      (lab_to_rgb(L[i].float(), true_ab[i].float()), "ground truth")]
        for ax, (image, name) in zip(axes[i], panels):
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(name)
        if row_labels:   # once per row, left of the first image
            axes[i][0].text(-0.04, 0.5, row_labels[i], transform=axes[i][0].transAxes,
                            ha="right", va="center", fontsize=8)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if title:
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.12 / n))   # leave room so the title doesn't cover the column names
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_color_comparison(L, preds, true_ab, path, title=None, row_labels=None):
    """One row per image: gray input | each model's colors | real colors.

    preds: list of (model name, ab [B, 2, H, W]); the other arguments as in save_color_grid.
    """
    n, columns = len(L), len(preds) + 2
    width = 2.5 * columns + (2 if row_labels else 0)
    fig, axes = plt.subplots(n, columns, figsize=(width, 2.5 * n), squeeze=False)
    for i in range(n):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Conversion from CIE-LAB")
            panels = ([(L[i, 0].float().cpu().numpy(), "gray input")]
                      + [(lab_to_rgb(L[i].float(), ab[i].float()), name) for name, ab in preds]
                      + [(lab_to_rgb(L[i].float(), true_ab[i].float()), "ground truth")])
        for ax, (image, name) in zip(axes[i], panels):
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None, vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(name, fontsize=9)
        if row_labels:
            axes[i][0].text(-0.04, 0.5, row_labels[i], transform=axes[i][0].transAxes,
                            ha="right", va="center", fontsize=8)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if title:
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.12 / n))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_species_scores(species_scores, path, k=10, label="mean PSNR (dB)"):
    """Horizontal bars: the k species with the lowest score (red) and the k with the highest (green).

    species_scores: {species name: mean score over its test images}
    """
    ranked = sorted(species_scores.items(), key=lambda item: item[1])
    shown = ranked[:k] + ranked[-k:]                       # k hardest, then k easiest
    names = [name for name, _ in shown]
    values = [value for _, value in shown]

    fig, ax = plt.subplots(figsize=(7, 0.3 * len(shown) + 1.2))
    ax.barh(range(len(shown)), values, color=["tab:red"] * k + ["tab:green"] * k)
    ax.set_yticks(range(len(shown)), names, fontsize=8)
    ax.set_xlim(min(values) - 1, max(values) + 0.5)        # zoom in: the differences are a few dB
    ax.set_xlabel(label)
    ax.set_title(f"{k} hardest (red) and {k} easiest (green) species to colorize")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
