"""What changes from one task to another during training (the Strategy pattern).

train_model() is the same loop for every task: epochs, optimizer, schedule, mixed precision,
checkpoints, early stopping, MLflow. What differs per task lives in a small Task class:
  - compute_loss():      how to get the loss (and the numbers to log) from one batch
  - extra_val_metrics(): optional scores that need the whole val set (e.g. BLEU for captions)
  - monitor and mode:    which val number picks the best model, and if higher or lower is better

Milestone 2 adds ColorizationTask (Step 2) and CaptioningTask (Step 4) here.
"""

import torch.nn as nn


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
