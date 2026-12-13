"""Training curves: train vs validation numbers per epoch."""

import os

import matplotlib.pyplot as plt

TITLES = {"loss": "Loss", "acc": "Accuracy"}


def plot_training_curves(history, path, marks=None):
    """Save one plot per number the task logs (loss and accuracy for classification,
    the L1 loss for colorization), train vs val, to `path`.

    marks: optional {epoch: label} drawn as dashed vertical lines, e.g. {6: "encoder unfrozen"}.
    """
    names = [key[len("train_"):] for key in history if key.startswith("train_")]
    epochs = range(1, len(history["train_" + names[0]]) + 1)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)

    for ax, name in zip(axes[0], names):
        ax.plot(epochs, history["train_" + name], label="train")
        if "val_" + name in history:
            ax.plot(epochs, history["val_" + name], label="val")
        for epoch, label in (marks or {}).items():
            ax.axvline(epoch, color="gray", linestyle="--", linewidth=1)
            ax.text(epoch, ax.get_ylim()[1], " " + label, va="top", fontsize=8, color="gray")
        ax.set_title(TITLES.get(name, name))
        ax.set_xlabel("epoch")
        ax.legend()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
