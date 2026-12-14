"""Color bins for colorization as classification (Milestone 2, Step 3, second experiment).

Why: with the L1 loss the model predicts ONE color per pixel. When a gray feather could be
red, blue or brown, the color with the lowest L1 error is a compromise between them, which
is dull (our L1 models reach only 64% of the real photos' colorfulness). Zhang et al.
(Colorful Image Colorization, ECCV 2016) instead let the model give a probability to every
possible color, and then pick a bold one from that distribution.

How:
  1. Bins. The ab plane is cut into 10×10 squares; we keep only the squares whose colors
     actually occur in our training photos (about 300 of them, like Zhang et al.'s 313).
  2. Soft target. A pixel's real ab is spread over its 5 nearest bin centers with a Gaussian
     (sigma 5), so near-identical colors in neighboring bins aren't counted as fully wrong.
  3. Rebalancing. Dull colors (sky, water, brown) are far more common than bright ones.
     Each pixel's loss is multiplied by a weight that is large for rare colors:
     w ∝ 1 / ((1 - λ)·p + λ/Q), p = smoothed bin frequency, λ = 0.5, scaled so the average
     weight over the training pixels is 1.
  4. Annealed mean. From the predicted probabilities: sharpen them (softmax with
     temperature T = 0.38), then take their average color. T = 1 gives the plain mean
     (dull again); T → 0 gives the single most likely bin (bold but patchy).

The bins and their frequencies are measured once on the train split and committed:
    python -m src.data.color_bins            -> configs/color_bins.json
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

BIN_SIZE = 10           # width of one square in ab units (Zhang et al.: 10)
AB_LIMIT = 110          # bin centers go from -110 to 110 in steps of 10 on both axes
DOWNSAMPLE = 4          # the loss is computed at 1/4 resolution (224 -> 56), like Zhang et al.
DEFAULT_PATH = "configs/color_bins.json"


def grid_centers():
    """All candidate bin centers, [n, 2] in ab units (23 × 23 = 529 of them)."""
    values = np.arange(-AB_LIMIT, AB_LIMIT + 1, BIN_SIZE, dtype=np.float32)
    a, b = np.meshgrid(values, values, indexing="ij")
    return np.stack([a.ravel(), b.ravel()], axis=1)


def rebalance_weights(prior, centers, lam=0.5, sigma=5.0):
    """Weights that make rare colors count more (Zhang et al., section 2.2).

    prior: [Q] how often each bin occurs in the training pixels (sums to 1)
    Returns [Q] weights whose average over the training pixels (sum of prior × weight) is 1.
    """
    prior = np.asarray(prior, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    # Smooth the frequencies with a Gaussian over the ab plane: neighboring colors are similar.
    d2 = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    kernel = np.exp(-d2 / (2 * sigma ** 2))
    smooth = kernel @ prior
    smooth /= smooth.sum()

    weights = 1.0 / ((1 - lam) * smooth + lam / len(prior))
    weights /= (prior * weights).sum()
    return weights.astype(np.float32)


def soft_encode(ab, centers, k=5, sigma=5.0):
    """Real colors -> soft targets over the bins.

    ab:      [B, 2, H, W] scaled like ColorizationDataset (ab / 128)
    centers: [Q, 2] bin centers in ab units
    Returns [B, Q, H, W]: for each pixel, weights on its k nearest bins (summing to 1).
    """
    B, _, H, W = ab.shape
    pixels = (ab.float() * 128).permute(0, 2, 3, 1).reshape(-1, 2)      # [N, 2] in ab units
    # float32 even under mixed precision: squared distances reach ~50,000, near float16's limit.
    with torch.autocast(ab.device.type, enabled=False):
        d2 = torch.cdist(pixels, centers.float()) ** 2                   # [N, Q]
    near_d2, near_idx = d2.topk(k, dim=1, largest=False)
    near_w = torch.softmax(-near_d2 / (2 * sigma ** 2), dim=1)           # Gaussian, normalized
    target = torch.zeros_like(d2).scatter_(1, near_idx, near_w)
    return target.view(B, H, W, -1).permute(0, 3, 1, 2)


def annealed_mean(logits, centers, temperature=0.38):
    """Bin scores -> one color per pixel, scaled like ColorizationDataset (ab / 128).

    logits: [B, Q, H, W]. Sharpen the probabilities with the temperature, then average the
    bin centers with them. Lower temperature = bolder colors.
    """
    probs = torch.softmax(logits.float() / temperature, dim=1)
    ab = torch.einsum("bqhw,qc->bchw", probs, centers)
    return ab / 128


def downsample(x):
    """The 1/4-resolution grid on which the bins are predicted and the loss is computed."""
    return F.avg_pool2d(x, DOWNSAMPLE)


def load_bins(path=DEFAULT_PATH):
    """Returns (centers [Q, 2], weights [Q]) as float32 tensors."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    centers = np.array(data["centers"], dtype=np.float32)
    weights = rebalance_weights(data["prior"], centers, data["lambda"], data["sigma"])
    return torch.from_numpy(centers), torch.from_numpy(weights)


def measure_bins(cfg, path=DEFAULT_PATH):
    """Count how often each ab square occurs in the TRAIN photos (at the loss's resolution),
    keep the squares that occur, and save their centers and frequencies."""
    from torch.utils.data import DataLoader

    from src.data.color import ColorizationDataset, get_color_transforms
    from src.data.dataloaders import load_splits

    # Train images only (never val or test), with the eval transforms: the plain photos.
    hf_train, _, train_indices, _ = load_splits(cfg)
    dataset = ColorizationDataset(hf_train, train_indices, get_color_transforms(cfg, train=False))
    train_loader = DataLoader(dataset, batch_size=64, num_workers=cfg["data"]["num_workers"])
    all_centers = grid_centers()
    counts = np.zeros(len(all_centers))
    for _, ab in train_loader:
        pixels = (downsample(ab) * 128).permute(0, 2, 3, 1).reshape(-1, 2).numpy()
        idx = np.clip(np.round((pixels + AB_LIMIT) / BIN_SIZE), 0, 2 * AB_LIMIT // BIN_SIZE).astype(int)
        flat = idx[:, 0] * (2 * AB_LIMIT // BIN_SIZE + 1) + idx[:, 1]
        counts += np.bincount(flat, minlength=len(all_centers))

    keep = counts > 0
    prior = counts[keep] / counts[keep].sum()
    data = {"bin_size": BIN_SIZE, "lambda": 0.5, "sigma": 5.0,
            "n_pixels": int(counts.sum()), "n_images": len(train_loader.dataset),
            "centers": all_centers[keep].tolist(), "prior": prior.tolist()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"{keep.sum()} bins used out of {len(all_centers)}, from {data['n_images']} train images "
          f"({data['n_pixels']:,} pixels at 56×56). Saved {path}")
    return data


if __name__ == "__main__":
    from src.utils.config import load_config, set_seed

    config = load_config("configs/color_resnet50_imagenet_bins.yaml")
    set_seed(config["seed"])
    measure_bins(config)
