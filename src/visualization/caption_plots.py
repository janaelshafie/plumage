"""Captioning figures: generated captions next to the references, and the LSTM's attention maps."""

import math
import os
import textwrap

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.visualization.gradcam import overlay, save_image_grid


def save_caption_examples(images, rows, path, title=None):
    """One row per image: the image, then the generated caption(s) and a few references as text.

    images: list of [H, W, 3] numpy arrays in [0, 1]
    rows:   list of dicts, one per image:
            {"label": text over the image (e.g. species),
             "generated": [(name, caption, score text)], e.g. [("beam 3", "this bird ...", "CIDEr 1.20")],
             "references": [reference captions]}
    """
    n = len(images)
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.6 * n), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 3.2]})
    for (image_ax, text_ax), image, row in zip(axes, images, rows):
        image_ax.imshow(image)
        image_ax.set_title(row.get("label", ""), fontsize=8)
        image_ax.axis("off")
        text_ax.axis("off")

        lines = [textwrap.fill(f"{name}: {caption}   ({score})", 100) for name, caption, score in row["generated"]]
        lines.append("references:")
        lines += [textwrap.fill(f"  - {ref}", 100, subsequent_indent="    ") for ref in row["references"]]
        text_ax.text(0, 1, "\n".join(lines), va="top", fontsize=8.5, transform=text_ax.transAxes)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def attention_heatmap(alpha, size):
    """One word's attention over the R regions [R] -> a [size, size] map in [0, 1].

    The 49 weights are a 7x7 grid over the image; it is resized smoothly to the image size and
    divided by its maximum, so every word's map uses the full color range (the map shows WHERE
    the decoder looks for that word, not how strongly compared with other words)."""
    side = int(math.isqrt(alpha.numel()))
    grid = alpha.float().view(1, 1, side, side)
    heat = F.interpolate(grid, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    return heat / heat.max().clamp(min=1e-8)


def save_attention_figure(image, caption, attention, path, title=None, columns=6):
    """The image, then one heatmap per generated word: where the LSTM decoder looked to write it.

    image:     [H, W, 3] numpy array in [0, 1]: the same resize + center crop the encoder saw,
               so the 7x7 regions line up with the picture
    caption:   the generated caption (text); attention row i belongs to word i
    attention: [words (+ <eos>), R] attention weights of the LSTM decoder
    """
    words = caption.split()
    shown = torch.from_numpy(image).permute(2, 0, 1).float()      # overlay() wants [3, H, W]
    panels = [(image, "input")]
    for i, word in enumerate(words + ["<eos>"]):
        if i >= len(attention):
            break
        panels.append((overlay(shown, attention_heatmap(attention[i], image.shape[0])), word))
    save_image_grid(panels, path, columns=columns, title=title or textwrap.fill(caption, 90))
