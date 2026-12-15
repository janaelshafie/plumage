"""What changes from one task to another during training (the Strategy pattern).

train_model() is the same loop for every task: epochs, optimizer, schedule, mixed precision,
checkpoints, early stopping, MLflow. What differs per task lives in a small Task class:
  - compute_loss():      how to get the loss (and the numbers to log) from one batch
  - extra_val_metrics(): optional scores that need the whole val set (e.g. BLEU for captions)
  - before_step():       optional work between backward() and the optimizer step (e.g. gradient clipping)
  - monitor and mode:    which val number picks the best model, and if higher or lower is better
  - on_epoch_end():      optional work after each epoch (e.g. save a figure of val predictions)

Milestone 2 adds ColorizationTask (Step 2) and CaptioningTask (Step 4) here.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.captions import PAD
from src.data.color_bins import downsample, soft_encode
from src.utils.tracking import log_text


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

    def before_step(self, model, optimizer, scaler):
        """Called after backward() and before optimizer.step(). Does nothing by default."""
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


class CaptioningTask(Task):
    """Milestone 2, Step 4: write the caption of an image, word by word.

    Teacher forcing: the decoder gets <bos> w1 ... wn and must predict w1 ... wn <eos>, so at every
    position the input is the REAL previous word (not the model's own guess). The loss is cross-entropy
    over the vocabulary, ignoring <pad>, with label smoothing 0.1 while training (the model is not
    pushed to be 100% sure of one word, because the 10 captions of an image use different words).
    Gradients are clipped, which keeps the LSTM from blowing up.

    The loss and `acc` are per WORD (<pad> not counted); the loss is the plain cross-entropy for train
    and val, so the two curves can be compared, and exp(loss) is the perplexity.

    Val BLEU-4 (Step 5) is measured every epoch on greedy captions of all val images.
    monitor: which val number picks the best model and stops early: "loss" (lowest, the default)
    or "bleu4" (highest). The loss checks single next words with the real previous words given;
    BLEU-4 checks the captions the model really writes, which is what we care about in the end.
    """

    def __init__(self, vocab, max_len, label_smoothing=0.1, grad_clip=5.0, n_samples=5, monitor="loss"):
        self.vocab = vocab
        self.max_len = max_len
        self.label_smoothing = label_smoothing
        self.grad_clip = grad_clip
        self.n_samples = n_samples
        self.monitor = monitor
        self.mode = "max" if monitor == "bleu4" else "min"
        self.epoch = 0

    def compute_loss(self, model, batch, device):
        features, captions = batch[0].to(device), batch[1].to(device)
        inputs, targets = captions[:, :-1], captions[:, 1:]       # shifted by one: predict the next word
        logits = model(features, inputs).float()                  # [B, T, V]
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = targets.reshape(-1)

        loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=PAD, label_smoothing=self.label_smoothing)
        with torch.no_grad():
            real = flat_targets != PAD
            n_words = real.sum().item()
            plain_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=PAD).item()
            correct = ((flat_logits.argmax(dim=1) == flat_targets) & real).sum().item()
        # n = number of words, so the trainer's average is the exact loss per word.
        return loss, {"loss": plain_loss * n_words, "acc": correct}, n_words

    def before_step(self, model, optimizer, scaler):
        scaler.unscale_(optimizer)      # gradients back to their real size (a no-op when AMP is off)
        nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)

    def extra_val_metrics(self, model, loader, device):
        """Greedy captions for every val image -> val BLEU-4 against all their references.
        A few of them are also printed and saved to MLflow, so we can SEE the model learning."""
        # Imported here so training code doesn't need pycocoevalcap at import time.
        from src.evaluation.caption_metrics import bleu4, generate_captions

        self.epoch += 1
        data = loader.dataset
        generated = generate_captions(model, data.features, self.vocab, self.max_len, device)

        picks = np.linspace(0, len(generated) - 1, self.n_samples).astype(int)      # spread over the val set
        lines = [f"val image {i}\n  generated: {generated[i]}\n  reference: {data.captions[i][0]}" for i in picks]
        text = "\n\n".join(lines)
        print(text)
        log_text(text, f"sample_captions/epoch_{self.epoch:02d}.txt")
        return {"bleu4": bleu4(generated, data.captions)}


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

    def extra_val_metrics(self, model, loader, device):
        """PSNR on the val set every epoch, so MLflow shows it next to the L1 loss.
        Only PSNR: SSIM and colorfulness would slow down every epoch (`analyze` computes them)."""
        from src.evaluation.color_metrics import evaluate_colorizer
        summary, _ = evaluate_colorizer(model, loader, device, only_psnr=True)
        return {"psnr": summary["psnr"]}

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


class ColorBinsTask(ColorizationTask):
    """Colorization as classification over color bins (Zhang et al., 2016), for BinUNetColorizer.

    Loss: cross-entropy between the predicted bin probabilities and the soft target (each real
    color spread over its 5 nearest bins), at 1/4 resolution, with each pixel weighted by how
    rare its color is (see src/data/color_bins.py). Without the weights the model would still
    favor the common dull colors.

    "loss" (val) picks the best epoch. "l1" is the L1 error of the final colors (annealed
    mean, full resolution), logged so the curves can be compared with the L1 models.
    """

    def compute_loss(self, model, batch, device):
        L, ab = batch[0].to(device), batch[1].to(device)
        logits = model.bin_logits(L).float()                         # [B, Q, H/4, W/4]
        target = soft_encode(downsample(ab), model.centers)          # [B, Q, H/4, W/4]
        pixel_weight = model.bin_weights[target.argmax(dim=1)]       # [B, H/4, W/4]
        cross_entropy = -(target * F.log_softmax(logits, dim=1)).sum(dim=1)
        loss = (pixel_weight * cross_entropy).mean()

        with torch.no_grad():
            l1 = F.l1_loss(model.logits_to_ab(logits, L.shape[-2:]), ab)
        n = len(L)
        return loss, {"loss": loss.item() * n, "l1": l1.item() * n}, n
