"""Colorization data (Lab conversion and dataset); no dataset download."""

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from src.data.color import ColorizationDataset, get_color_transforms, lab_to_rgb
from src.utils.config import load_config


def fake_rows(n):
    """A list of rows shaped like the HF dataset, with random color images."""
    rng = np.random.default_rng(0)
    return [{"image": Image.fromarray(rng.integers(0, 256, (300, 260, 3), dtype=np.uint8))} for _ in range(n)]


def test_colorization_batch_shapes_and_ranges():
    cfg = load_config("configs/base.yaml")
    dataset = ColorizationDataset(fake_rows(4), [0, 1, 2, 3], get_color_transforms(cfg, train=True))
    L, ab = next(iter(DataLoader(dataset, batch_size=4)))
    assert L.shape == (4, 1, 224, 224)
    assert ab.shape == (4, 2, 224, 224)
    assert L.min() >= 0 and L.max() <= 1
    assert ab.abs().max() <= 1


def test_lab_round_trip_gives_back_the_image():
    cfg = load_config("configs/base.yaml")
    row = fake_rows(1)
    dataset = ColorizationDataset(row, [0], get_color_transforms(cfg, train=False))
    L, ab = dataset[0]
    rgb = lab_to_rgb(L, ab)
    original = np.asarray(get_color_transforms(cfg, train=False)(row[0]["image"])) / 255
    assert np.abs(rgb - original).max() < 0.01
