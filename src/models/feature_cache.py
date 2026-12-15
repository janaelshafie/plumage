"""Frozen-encoder features for captioning, computed once and saved to disk.

The brief says the captioning encoder is frozen. A frozen encoder always gives the same
features for the same image, so we run it ONE time over train / val / test and train the
decoders on the saved features. This is many times faster than running ResNet-50 on every
image in every epoch.

What we lose: image augmentation. Random crops and flips would give different features every
epoch, but a cache has exactly one feature map per image (computed from the plain
resize 256 + center crop 224 image). With a frozen encoder this is acceptable: the decoder
still sees a different caption of the image every epoch, and the cache is what makes the
20-30 epochs of training affordable.

Each file holds, for one split:
    {"features": float16 tensor [N, 49, C], "captions": list of N lists of cleaned captions}
49 = the 7x7 regions of the feature map, C = 2048 (ResNet-50) or 512 (scratch CNN).
Files are saved to outputs/features/<encoder checkpoint name>_<split>.pt
"""

import os
import random

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.captions import CaptionDataset, collate_captions
from src.data.cub_dataset import load_cub
from src.data.splits import get_train_val_indices
from src.data.transforms import get_eval_transforms
from src.models.classifier import load_checkpoint
from src.utils.config import get_device

SPLITS = ("train", "val", "test")


def feature_path(cfg, split):
    """outputs/features/cls_resnet50_finetune_best_train.pt (named after the encoder checkpoint,
    so features from the scratch CNN never overwrite the ResNet-50 ones)."""
    stem = os.path.splitext(os.path.basename(cfg["model"]["encoder_checkpoint"]))[0]
    return os.path.join(cfg["output_dir"], "features", f"{stem}_{split}.pt")


def get_split(cfg, split):
    """Return (hf_data, indices) for "train", "val" or "test": the same images as Milestone 1
    (val = the saved val_indices.json, train = the rest minus the 5 duplicates)."""
    if split == "test":
        hf_test = load_cub("test", cfg)
        return hf_test, list(range(len(hf_test)))

    hf_train = load_cub("train", cfg)
    train_indices, val_indices = get_train_val_indices(cfg, list(hf_train["label"]))
    if split == "val":
        return hf_train, val_indices

    duplicates = set(cfg["data"]["exclude_train_files"])
    file_names = hf_train["file_name"]
    return hf_train, [i for i in train_indices if file_names[i] not in duplicates]


@torch.no_grad()
def extract_features(cfg, split, encoder, transform, device):
    """Run the frozen encoder over one split. Returns {"features": [N, R, C] float16, "captions": ...}."""
    hf_data, indices = get_split(cfg, split)
    # CaptionDataset in "eval" mode gives (image, all cleaned reference captions), which is what we
    # need to save next to the features. It doesn't need the vocabulary in this mode.
    dataset = CaptionDataset(hf_data, indices, transform, vocab=None, mode="eval",
                             max_len=cfg["captions"]["max_len"])
    loader = DataLoader(dataset, batch_size=cfg["data"]["batch_size"], shuffle=False,
                        num_workers=cfg["data"]["num_workers"], collate_fn=collate_captions)

    features, captions = [], []
    use_amp = device.type == "cuda"
    for images, references in tqdm(loader, desc=f"features/{split}"):
        with torch.autocast(device.type, enabled=use_amp):
            regions = encode_regions(encoder, images.to(device))
        features.append(regions.half().cpu())
        captions.extend(references)
    return {"features": torch.cat(features), "captions": captions}


def encode_regions(encoder, images):
    """Images [B, 3, 224, 224] -> region features [B, 49, C]: one C-dimensional vector per image region."""
    feature_map = encoder.forward_features(images)                             # [B, C, 7, 7]
    return feature_map.flatten(2).transpose(1, 2)


def load_frozen_encoder(cfg, device):
    """The Milestone 1 encoder named in model.encoder_checkpoint (eval mode) and the transform for its images.

    The encoder's OWN config decides the normalization (ImageNet for ResNet-50, CUB for the scratch CNN).
    Used for the cache and by `predict`, so a new photo is prepared exactly like the cached images.
    """
    checkpoint_path = cfg["model"]["encoder_checkpoint"]
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"{checkpoint_path} not found. Download the Milestone 1 checkpoint from the team Drive "
            f"into outputs/checkpoints/ (see the README).")
    model, encoder_cfg = load_checkpoint(checkpoint_path, device)
    return model.encoder.eval(), get_eval_transforms(encoder_cfg)


def ensure_features(cfg):
    """Make sure the feature files of train, val and test exist. Only missing ones are computed."""
    missing = [s for s in SPLITS if not os.path.exists(feature_path(cfg, s))]
    if not missing:
        print("Cached features found, skipping the encoder.")
        return

    device = get_device()
    encoder, transform = load_frozen_encoder(cfg, device)

    for split in missing:
        data = extract_features(cfg, split, encoder, transform, device)
        path = feature_path(cfg, split)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(data, path)
        print(f"Saved {tuple(data['features'].shape)} features to {path}")


def load_features(cfg, split):
    return torch.load(feature_path(cfg, split), weights_only=False)


class CachedCaptionDataset(Dataset):
    """(features, caption) pairs read from the cached features, no images involved.

    mode "train": one item per image; the caption is ONE random caption out of its 10, picked again
                  every time, so each epoch sees different sentences (same idea as CaptionDataset).
    mode "val":   one item per (image, caption) pair, always in the same order. The val loss is then
                  measured on all ~6,000 captions, so it doesn't jump around because of random picks.
    mode "eval":  one item per image: (features, list of ALL reference captions as text), for the metrics.
    Train and val items are (features [R, C] float32, caption ids [T]); use collate_captions to batch them.
    """

    def __init__(self, data, vocab, mode, max_len):
        self.features = data["features"]     # [N, R, C] float16
        self.captions = data["captions"]     # N lists of cleaned captions
        self.vocab = vocab
        self.mode = mode
        self.max_len = max_len
        if mode == "val":
            self.pairs = [(i, j) for i, caps in enumerate(self.captions) for j in range(len(caps))]

    def __len__(self):
        return len(self.pairs) if self.mode == "val" else len(self.features)

    def __getitem__(self, i):
        if self.mode == "eval":
            return self.features[i].float(), self.captions[i]
        if self.mode == "val":
            image_i, caption_i = self.pairs[i]
        else:
            image_i, caption_i = i, random.randrange(len(self.captions[i]))
        ids = self.vocab.encode(self.captions[image_i][caption_i], self.max_len)
        return self.features[image_i].float(), torch.tensor(ids)


def build_caption_loaders(cfg, vocab):
    """Return (train_loader, val_loader) on cached features. Computes the cache first if it is missing."""
    ensure_features(cfg)
    max_len = cfg["captions"]["max_len"]
    batch_size = cfg["data"]["batch_size"]

    train_set = CachedCaptionDataset(load_features(cfg, "train"), vocab, "train", max_len)
    val_set = CachedCaptionDataset(load_features(cfg, "val"), vocab, "val", max_len)
    # num_workers=0: the data is already in memory, workers would only copy it.
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_captions)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_captions)
    return train_loader, val_loader
