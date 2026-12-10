"""Captioning data: the vocabulary (words <-> numbers) and the image + caption dataset.

A model can't read words, only numbers. The Vocabulary gives every word an id (made-up ids here):
    "this bird has a red head" -> [1, 532, 52, 211, 4, 381, 233, 2]
                                   ^ <bos>                      ^ <eos>
"""

import json
import random
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.data.text import clean_captions, tokenize

# Special tokens, always the first 4 ids.
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
#  <pad>: filler so all captions in a batch have the same length (ignored by the loss)
#  <bos>: "begin of sentence", the first input word when the model starts writing
#  <eos>: "end of sentence", the model writes it when it is done
#  <unk>: "unknown", replaces every word that is not in the vocabulary


class Vocabulary:
    def __init__(self, words):
        self.itos = list(words)                                # id -> word ("index to string")
        self.stoi = {w: i for i, w in enumerate(self.itos)}    # word -> id ("string to index")

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, captions, min_freq):
        """Keep words seen at least min_freq times. Rarer words (mostly typos, see EDA) become <unk>."""
        counts = Counter(w for c in captions for w in tokenize(c))
        words = sorted(w for w, n in counts.items() if n >= min_freq)
        return cls(SPECIALS + words)

    def encode(self, caption, max_len=None):
        """Caption -> ids: <bos>, the first max_len words, <eos>."""
        words = tokenize(caption)[:max_len]
        return [BOS] + [self.stoi.get(w, UNK) for w in words] + [EOS]

    def decode(self, ids):
        """Ids -> caption. Stops at <eos> and skips <pad> and <bos>."""
        words = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                words.append(self.itos[i])
        return " ".join(words)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f, indent=0)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


class CaptionDataset(Dataset):
    """Gives (image, caption) pairs.

    hf_data, indices, transform: same as CUBDataset (the usual Milestone 1 image transforms)
    mode "train": the caption is ONE random caption out of the 10, as a tensor of ids.
                  A new one is picked every time, so each epoch sees different captions.
    mode "eval":  the caption is the list of ALL reference captions (text), for the metrics.
    """

    def __init__(self, hf_data, indices, transform, vocab, mode, max_len):
        self.hf_data = hf_data
        self.indices = indices
        self.transform = transform
        self.vocab = vocab
        self.mode = mode
        self.max_len = max_len

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.hf_data[self.indices[i]]
        image = self.transform(row["image"].convert("RGB"))
        captions = clean_captions(row["description"])
        if self.mode == "train":
            ids = self.vocab.encode(random.choice(captions), self.max_len)
            return image, torch.tensor(ids)
        return image, captions


def build_vocab(cfg):
    """Build the vocabulary from the TRAIN captions only (never val or test) and save it."""
    from src.data.cub_dataset import load_cub
    from src.data.splits import get_train_val_indices

    hf_train = load_cub("train", cfg)
    train_indices, _ = get_train_val_indices(cfg, list(hf_train["label"]))
    descriptions = hf_train["description"]   # read only the text column, not the images
    captions = [c for i in train_indices for c in clean_captions(descriptions[i])]

    cap_cfg = cfg["captions"]
    vocab = Vocabulary.build(captions, cap_cfg["min_freq"])
    vocab.save(cap_cfg["vocab_path"])

    # Numbers for the report: how big the vocabulary is and how many words become <unk>.
    words = [w for c in captions for w in tokenize(c)]
    n_unk = sum(w not in vocab.stoi for w in words)
    print(f"train captions: {len(captions)}, distinct words: {len(set(words))}")
    print(f"vocabulary size: {len(vocab)} (incl. 4 special tokens), saved to {cap_cfg['vocab_path']}")
    print(f"<unk> rate: {n_unk / len(words):.2%} of train words")
    return vocab


def collate_captions(batch):
    """Put a list of (image, caption) into one batch.

    Train: captions have different lengths, so they are padded with <pad> to the longest one
           -> images [B, 3, H, W], captions [B, T].
    Eval:  captions stay a list of lists of text.
    """
    images, captions = zip(*batch)
    images = torch.stack(images)
    if isinstance(captions[0], torch.Tensor):
        return images, pad_sequence(captions, batch_first=True, padding_value=PAD)
    return images, list(captions)


if __name__ == "__main__":
    # python -m src.data.captions  ->  builds configs/vocab.json
    from src.utils.config import load_config
    build_vocab(load_config("configs/base.yaml"))
