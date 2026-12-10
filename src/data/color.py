"""Colorization data: the CIE Lab color space and the gray -> color dataset.

Lab describes a color with 3 numbers:
  L     = lightness, 0 (black) to 100 (white). L alone IS the grayscale image.
  a, b  = the color itself (a: green <-> red, b: blue <-> yellow), about -128 to 127.
So the model gets L as input and only has to predict ab; it never has to redraw the brightness.
"""

import numpy as np
import torch
from skimage.color import lab2rgb, rgb2lab
from torch.utils.data import Dataset
from torchvision import transforms as T


def rgb_to_lab(img):
    """PIL RGB image -> Lab numpy array [H, W, 3] (L in 0..100, ab in about -128..127)."""
    return rgb2lab(np.asarray(img)).astype(np.float32)


def lab_to_rgb(L, ab):
    """Scaled tensors (as given by ColorizationDataset or predicted by the model) -> RGB image.

    L: [1, H, W] in [0, 1], ab: [2, H, W] in about [-1, 1].
    Returns a numpy array [H, W, 3] with values in [0, 1], ready for matplotlib or metrics.
    """
    lab = torch.cat([L * 100, ab * 128], dim=0)          # undo the scaling -> [3, H, W]
    lab = lab.detach().cpu().permute(1, 2, 0).numpy()    # skimage wants [H, W, 3]
    return lab2rgb(lab.astype(np.float64))


def get_color_transforms(cfg, train):
    """Geometric changes only. No color jitter: it would change the colors we want to predict.

    The result is still a PIL image; ColorizationDataset turns it into Lab tensors.
    """
    size = cfg["data"]["image_size"]
    aug = cfg["data"]["augment"]
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=aug["crop_scale"]),
            T.RandomHorizontalFlip(aug["hflip_p"]),
        ])
    return T.Compose([
        T.Resize(aug["eval_resize"]),
        T.CenterCrop(size),
    ])


class ColorizationDataset(Dataset):
    """Gives (L, ab) pairs: the gray input and the color target.

    hf_data, indices: same as CUBDataset (which rows of the HF split to use)
    transform:        from get_color_transforms()
    L:  [1, H, W], scaled to [0, 1]        (L / 100)
    ab: [2, H, W], scaled to about [-1, 1] (ab / 128), so it matches the model's tanh output
    """

    def __init__(self, hf_data, indices, transform):
        self.hf_data = hf_data
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.hf_data[self.indices[i]]
        # The 8 grayscale CUB images become RGB with equal channels, so their ab target is ~0 (gray).
        image = self.transform(row["image"].convert("RGB"))
        lab = torch.from_numpy(rgb_to_lab(image)).permute(2, 0, 1)   # [H, W, 3] -> [3, H, W]
        L = lab[:1] / 100
        ab = lab[1:] / 128
        return L, ab
