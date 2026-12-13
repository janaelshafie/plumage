"""What changes from one task to another during training (the Strategy pattern).

train_model() is the same loop for every task: epochs, optimizer, schedule, mixed precision,
checkpoints, early stopping, MLflow. What differs per task lives in a small Task class:
  - compute_loss():      how to get the loss (and the numbers to log) from one batch
  - extra_val_metrics(): optional scores that need the whole val set (e.g. BLEU for captions)
  - monitor and mode:    which val number picks the best model, and if higher or lower is better
  - on_epoch_end():      optional work after each epoch (e.g. save a figure of val predictions)

Milestone 2 adds ColorizationTask (Step 2) and CaptioningTask (Step 4) here.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class Task:
    monitor = "loss"   # name of the val number that picks the best model
    mode = "min"       # "min": lower is better, "max": higher is better

    def compute_loss(self, model, batch, device):
        """Return (loss, sums, n):
        loss: the tensor to call backward() on
        sums: {name: value summed over the batch}, e.g. {"loss": ..., "acc": number correct}
        n:    number of samples in the batch (the trainer divides the sums by the total n)
        """
        raise NotImplementedError

    def extra_val_metrics(self, model, loader, device):
        """Scores that can't be summed batch by batch. None by default."""
        return {}

    def on_epoch_end(self, model, epoch, device):
        """Called once after every epoch (after validation). Does nothing by default."""


class ClassificationTask(Task):
    """The Milestone 1 task: pick 1 of 200 species. Cross-entropy loss, best model = best val accuracy."""

    monitor = "acc"
    mode = "max"

    def __init__(self):
        self.criterion = nn.CrossEntropyLoss()

    def compute_loss(self, model, batch, device):
        images, labels = batch[0].to(device), batch[1].to(device)
        outputs = model(images)
        loss = self.criterion(outputs, labels)
        n = len(labels)
        correct = (outputs.argmax(dim=1) == labels).sum().item()
        return loss, {"loss": loss.item() * n, "acc": correct}, n


class ColorizationTask(Task):
    """Milestone 2: gray (L) -> color (ab). L1 loss on ab; best model = lowest val L1 ("loss").

    Why L1 and not L2 (mean squared error): a gray feather could be brown, red or blue. When
    the model is unsure, L2 is smallest for the average of those colors, which is a dull
    grey-brown (Zhang et al., 2016, section 3). L1 is smallest for the median, which is still
    a compromise but much less washed out, and it punishes big color errors less, so the model
    is not pushed as hard toward "safe" grey.

    preview: optional (L, ab) batch of fixed val images. Every `preview_every` epochs (and after
    epoch 1) the model colorizes them and a gray | ours | ground truth grid is saved to
    `preview_dir` and to MLflow, to see if colors are coming out during training.
    """

    monitor = "loss"
    mode = "min"

    def __init__(self, preview=None, preview_dir=None, preview_every=2):
        self.preview = preview
        self.preview_dir = preview_dir
        self.preview_every = preview_every
        self.preview_paths = []

    def compute_loss(self, model, batch, device):
        L, ab = batch[0].to(device), batch[1].to(device)
        pred = model(L)
        # float(): with mixed precision the output may be float16; the loss is computed in float32.
        loss = F.l1_loss(pred.float(), ab)
        n = len(L)
        return loss, {"loss": loss.item() * n}, n

    def on_epoch_end(self, model, epoch, device):
        if self.preview is None or not (epoch == 1 or epoch % self.preview_every == 0):
            return
        # Imported here so training code doesn't need matplotlib/MLflow at import time.
        from src.utils.tracking import log_file
        from src.visualization.color_plots import save_color_grid

        L, ab = self.preview
        was_training = model.training
        model.eval()
        with torch.no_grad():
            pred = model(L.to(device)).cpu()
        model.train(was_training)

        path = os.path.join(self.preview_dir, f"epoch_{epoch:02d}.png")
        save_color_grid(L, pred, ab, path, title=f"epoch {epoch}")
        log_file(path)
        self.preview_paths.append(path)
