"""Vocabulary and caption dataset; no dataset download."""

import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.captions import BOS, EOS, PAD, UNK, CaptionDataset, Vocabulary, collate_captions
from src.data.transforms import get_eval_transforms
from src.utils.config import load_config

CAPTIONS = ["this bird has a red head", "this bird has a blue head", "a small bird with a red belly"]


def test_vocab_keeps_frequent_words_only():
    vocab = Vocabulary.build(CAPTIONS, min_freq=2)
    assert vocab.itos[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"]
    assert "bird" in vocab.stoi and "belly" not in vocab.stoi   # "belly" is seen once


def test_encode_decode_round_trip():
    vocab = Vocabulary.build(CAPTIONS, min_freq=1)
    for caption in CAPTIONS:
        assert vocab.decode(vocab.encode(caption)) == caption


def test_encode_adds_bos_eos_unk_and_cuts():
    vocab = Vocabulary.build(CAPTIONS, min_freq=2)
    ids = vocab.encode("a red zebra", max_len=2)
    assert ids == [BOS, vocab.stoi["a"], vocab.stoi["red"], EOS]
    assert vocab.encode("zebra") == [BOS, UNK, EOS]


def test_save_load(tmp_path):
    vocab = Vocabulary.build(CAPTIONS, min_freq=1)
    vocab.save(tmp_path / "vocab.json")
    assert Vocabulary.load(tmp_path / "vocab.json").itos == vocab.itos


def fake_rows(n):
    """Rows shaped like the HF dataset: an image and the 10 captions in one string."""
    return [{"image": Image.new("RGB", (300, 260)), "description": "\n".join(CAPTIONS)} for _ in range(n)]


def test_caption_batch_shapes():
    cfg = load_config("configs/base.yaml")
    vocab = Vocabulary.build(CAPTIONS, min_freq=1)
    transform = get_eval_transforms(cfg)

    train_set = CaptionDataset(fake_rows(4), [0, 1, 2, 3], transform, vocab, "train", max_len=25)
    images, captions = next(iter(DataLoader(train_set, batch_size=4, collate_fn=collate_captions)))
    assert images.shape == (4, 3, 224, 224)
    assert captions.dim() == 2 and captions.shape[0] == 4    # [B, T]
    assert (captions[:, 0] == BOS).all()
    assert ((captions == EOS).sum(dim=1) == 1).all()         # one <eos> per caption, the rest is <pad>
    assert captions.dtype == torch.long and PAD == 0

    eval_set = CaptionDataset(fake_rows(2), [0, 1], transform, vocab, "eval", max_len=25)
    images, references = next(iter(DataLoader(eval_set, batch_size=2, collate_fn=collate_captions)))
    assert references == [CAPTIONS, CAPTIONS]
