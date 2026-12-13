"""Training loop shared by all tasks (classification, colorization, captioning).

What is different per task (loss, metrics, which number picks the best model)
comes from a Task object, see tasks.py. Settings come from the `train:` section
of the config: epochs, lr, weight_decay, early_stopping_patience, amp, checkpoint_dir.
"""

import os

import torch

from src.training.tasks import ClassificationTask
from src.utils.config import get_device
from src.utils.tracking import log_metrics


def run_epoch(model, loader, task, device, optimizer=None, scaler=None, use_amp=False):
    """Go over every batch once. Trains if an optimizer is given, otherwise only measures.

    Returns the task's numbers averaged over all samples, e.g. {"loss": 1.23, "acc": 0.45}.
    """
    training = optimizer is not None
    model.train(training)
    totals, count = {}, 0

    # No gradients when only measuring: faster and uses less memory.
    with torch.set_grad_enabled(training):
        for batch in loader:
            # Mixed precision: on the GPU some math runs in float16, which is faster.
            with torch.autocast(device.type, enabled=use_amp):
                loss, sums, n = task.compute_loss(model, batch, device)

            if training:
                optimizer.zero_grad()
                # The scaler scales the loss up so small float16 gradients don't become 0.
                # When AMP is off it does nothing and this is a normal backward + step.
                scaler.scale(loss).backward()
                task.before_step(model, optimizer, scaler)   # e.g. gradient clipping (nothing for classification)
                scaler.step(optimizer)
                scaler.update()

            for name, value in sums.items():
                totals[name] = totals.get(name, 0.0) + value
            count += n

    return {name: value / count for name, value in totals.items()}


def train_model(model, train_loader, val_loader, cfg, run_name, task=None):
    """Train with AdamW and a cosine learning-rate schedule.

    After every epoch we check the val number named by task.monitor (val accuracy for classification):
      - if it is the best so far, the model is saved as a checkpoint
      - if it hasn't improved for `early_stopping_patience` epochs, we stop

    task: a Task from tasks.py. None means classification, so Milestone 1 code works unchanged.
    Returns (history, checkpoint_path). history has one value per epoch for every number,
    e.g. train_loss, train_acc, val_loss, val_acc for classification.
    """
    task = task or ClassificationTask()
    train_cfg = cfg["train"]
    epochs = train_cfg["epochs"]
    patience = train_cfg["early_stopping_patience"]

    device = get_device()
    model.to(device)
    use_amp = train_cfg["amp"] and device.type == "cuda"

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    # Lowers the learning rate smoothly from lr to ~0 over all epochs.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(train_cfg["checkpoint_dir"], exist_ok=True)
    checkpoint_path = os.path.join(train_cfg["checkpoint_dir"], run_name + "_best.pt")

    history = {}
    best = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, task, device, optimizer, scaler, use_amp)
        val_metrics = run_epoch(model, val_loader, task, device)
        val_metrics.update(task.extra_val_metrics(model, val_loader, device))
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # Same names as in Milestone 1: history "train_loss", MLflow "train/loss", ...
        for split, metrics in [("train", train_metrics), ("val", val_metrics)]:
            for name, value in metrics.items():
                history.setdefault(f"{split}_{name}", []).append(value)
            log_metrics({f"{split}/{name}": value for name, value in metrics.items()}, step=epoch)
        log_metrics({"lr": lr}, step=epoch)

        train_text = " ".join(f"{name} {value:.3f}" for name, value in train_metrics.items())
        val_text = " ".join(f"{name} {value:.3f}" for name, value in val_metrics.items())
        print(f"epoch {epoch}/{epochs}  train {train_text}  val {val_text}")

        score = val_metrics[task.monitor]
        improved = best is None or (score > best if task.mode == "max" else score < best)
        if improved:
            best = score
            epochs_without_improvement = 0
            # The val numbers are saved as "val_loss", "val_acc", ... (as in Milestone 1).
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "config": cfg,
                        **{f"val_{name}": value for name, value in val_metrics.items()}},
                       checkpoint_path)
            print("  new best model saved")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping: val {task.monitor} did not improve for {patience} epochs")
                break

    print(f"Best val {task.monitor}: {best:.3f}")
    return history, checkpoint_path
