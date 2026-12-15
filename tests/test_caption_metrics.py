"""Captioning metrics on hand-written captions (Step 5); no dataset, checkpoint or network needed."""

import shutil

import pytest
import torch

from src.data.captions import Vocabulary
from src.evaluation.caption_metrics import bleu4, caption_statistics, generate_captions, score_captions, words_of
from src.models.captioner import build_captioner
from src.utils.config import load_config

# Three images, a few references each. Every reference starts with the same generic words, like CUB's.
REFERENCES = [
    ["this bird has a red crown and a black wing", "a small bird with a red crown and black wings",
     "this bird has a bright red head and black wings"],
    ["this bird has a yellow belly and a grey back", "a yellow bird with a grey back and a short beak",
     "this bird has a yellow breast and grey wings"],
    ["this bird is white with a long orange bill", "a white bird with a long orange beak",
     "this bird has a white body and a long orange bill"],
]
GOOD = ["this bird has a red crown and black wings", "this bird has a yellow belly and a grey back",
        "a white bird with a long orange bill"]
BAD = ["this bird has a blue tail", "this bird is small and brown", "a green bird on a branch"]


def test_words_of_normalizes_like_the_vocabulary():
    assert words_of("This bird has a RED head.") == "this bird has a red head"
    assert words_of("it's  small, with a short beak!") == "it's small with a short beak"


def test_copy_of_a_reference_gets_full_bleu():
    summary, per_image = score_captions([REFERENCES[0][0]], [REFERENCES[0]], use_meteor=False)
    for n in range(1, 5):
        assert summary[f"bleu{n}"] == pytest.approx(1.0, abs=1e-6)
    assert summary["rouge_l"] == pytest.approx(1.0)


def test_good_captions_beat_bad_ones_on_every_metric():
    good, _ = score_captions(GOOD, REFERENCES, use_meteor=False)
    bad, _ = score_captions(BAD, REFERENCES, use_meteor=False)
    for name in ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider"]:
        assert good[name] > bad[name], name
    assert bleu4(GOOD, REFERENCES) == pytest.approx(good["bleu4"])


def test_cider_rewards_specific_words_more_than_generic_ones():
    """'this bird has a' is in almost every reference, so CIDEr gives it little weight (low IDF).
    The specific caption shares fewer words with the references than the generic one,
    but they are words that describe THIS bird."""
    generic = ["this bird has a bird", "this bird has a bird", "this bird has a bird"]
    specific = ["red crown black wing", "yellow belly grey back", "white long orange bill"]
    generic_scores, _ = score_captions(generic, REFERENCES, use_meteor=False)
    specific_scores, _ = score_captions(specific, REFERENCES, use_meteor=False)
    assert specific_scores["cider"] > generic_scores["cider"]


def test_per_image_scores_find_the_best_caption():
    mixed = [GOOD[0], BAD[1], GOOD[2]]
    _, per_image = score_captions(mixed, REFERENCES, use_meteor=False)
    for name in ["bleu4", "rouge_l", "cider"]:
        assert len(per_image[name]) == 3
        assert min(range(3), key=lambda i: per_image[name][i]) == 1    # the bad caption scores lowest


@pytest.mark.skipif(shutil.which("java") is None, reason="METEOR runs a Java program")
def test_meteor_matches_stems():
    """METEOR matches 'wings' with 'wing' and 'beaks' with 'beak'; exact-word metrics don't."""
    refs = [["a bird with a red wing and a short beak"]]
    summary, _ = score_captions(["a bird with red wings and a short beaks"], refs)
    exact, _ = score_captions(["a bird with red frogs and a short trees"], refs)
    assert summary["meteor"] > exact["meteor"]


def test_caption_statistics():
    stats = caption_statistics(["a red bird", "a red bird", "a blue bird"], train_captions=["A red bird."])
    assert stats["vocab_used"] == 4
    assert stats["mean_length"] == pytest.approx(3.0)
    assert stats["copied"] == pytest.approx(2 / 3)


def test_generate_captions_for_cached_features():
    vocab = Vocabulary.build([c for refs in REFERENCES for c in refs], min_freq=1)
    cfg = load_config("configs/cap_lstm_attention.yaml")
    cfg["model"].update(d_model=16, embed_dim=16, hidden_dim=16, attention_dim=16)
    model = build_captioner(cfg, len(vocab), feature_dim=8)
    features = torch.randn(5, 49, 8).half()                            # like the cache: float16
    for method in ["greedy", "beam"]:
        captions, attentions = generate_captions(model, features, vocab, max_len=6, device=torch.device("cpu"),
                                                 method=method, beam_size=2, batch_size=2, return_attention=True)
        assert len(captions) == 5 and all(isinstance(c, str) for c in captions)
        for caption, attention in zip(captions, attentions):
            assert attention.shape[1] == 49
            assert attention.shape[0] <= len(caption.split()) + 1      # one row per word (+ <eos>)
