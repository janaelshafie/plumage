"""Colorization figures."""

import os
import warnings

import matplotlib.pyplot as plt

from src.data.color import lab_to_rgb


def save_color_grid(L, pred_ab, true_ab, path, title=None):
    """One row per image: gray input | model's colors | real colors.

    L: [B, 1, H, W], pred_ab / true_ab: [B, 2, H, W], scaled like ColorizationDataset.
    """
    # lab2rgb warns when a predicted color is outside what a screen can show and clips it;
    # that is expected for model outputs, so the warning is not printed every epoch.
    n = len(L)
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.5 * n), squeeze=False)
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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if title:
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.12 / n))   # leave room so the title doesn't cover the column names
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
