"""Captioning metrics

Every generated caption is compared with ALL the reference captions of its image (10 in CUB):
a caption is good if it says what the people describing the bird said, in any of their words.

  bleu1..bleu4  n-gram precision: the share of the caption's 1-, 2-, 3- and 4-word sequences that
                appear in a reference, with a penalty for captions shorter than the references.
                BLEU-4 is the usual one. Computed over the whole test set at once (corpus BLEU).
  meteor        matches words one to one with the best reference, also through stems ("wings" =
                "wing") and synonyms; combines precision and recall and penalizes scrambled order.
  rouge_l       longest common subsequence with the references (words in the same order, gaps allowed).
  cider         CIDEr-D: consensus with the references. n-grams are weighted by TF-IDF, so the words that
                EVERY bird caption has ("this bird has") count little and the ones specific to this
                image ("yellow crown") count a lot. The main metric of captioning papers. Scale 0..10.
  vocab_used    how many different words the model uses over the whole test set.
  copied        share of generated captions that are word for word a TRAIN caption (memorizing).
  mean_length   average number of words per generated caption.

We use pycocoevalcap, the official COCO caption evaluation code, so our numbers are computed the same
way as published ones. METEOR runs the original METEOR 1.5 Java program, so it needs Java; without
Java it is skipped (None). Instead of COCO's Java tokenizer we split the words with our own tokenize()
(lowercase, no punctuation), the same one the vocabulary uses, for references and captions alike.
"""

import shutil

import numpy as np
import torch

from src.data.text import clean_caption, tokenize

# Names in the order used in tables.
METRICS = ["bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider"]


def words_of(caption):
    """'This bird has a RED head.' -> 'this bird has a red head' (what the metrics compare)."""
    return " ".join(tokenize(clean_caption(caption)))


def as_coco(generated, references):
    """pycocoevalcap wants {image id: [captions]} for both: one generated caption, all the references."""
    gts = {i: [words_of(r) for r in refs] for i, refs in enumerate(references)}
    res = {i: [words_of(g)] for i, g in enumerate(generated)}
    return gts, res


def bleu4(generated, references):
    """Corpus BLEU-4 only (fast, pure Python): used on the val set every epoch."""
    from pycocoevalcap.bleu.bleu import Bleu
    score, _ = Bleu(4).compute_score(*as_coco(generated, references), verbose=0)
    return float(score[3])


def score_captions(generated, references, train_captions=None, use_meteor=True):
    """Score captions of any captioner (ours or BLIP) against the references, the same way.

    generated:      list of N captions (text)
    references:     list of N lists of reference captions (text)
    train_captions: optional list of all train captions, for the `copied` number
    Returns (summary, per_image):
      summary   = {metric: score over the whole set}, plus vocab_used, copied, mean_length
      per_image = {"bleu4", "meteor", "rouge_l", "cider": list of N scores}, to find good and bad examples
    """
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    gts, res = as_coco(generated, references)
    summary, per_image = {}, {}

    bleu, bleu_per_image = Bleu(4).compute_score(gts, res, verbose=0)
    for n in range(4):
        summary[f"bleu{n + 1}"] = float(bleu[n])
    per_image["bleu4"] = [float(s) for s in bleu_per_image[3]]

    summary["meteor"] = None
    if use_meteor and shutil.which("java"):
        from pycocoevalcap.meteor.meteor import Meteor
        score, scores = Meteor().compute_score(gts, res)    # starts the Java program, which stops when done
        summary["meteor"], per_image["meteor"] = float(score), [float(s) for s in scores]
    elif use_meteor:
        print("Java not found: METEOR is skipped (it runs the original METEOR 1.5 .jar).")

    for name, scorer in [("rouge_l", Rouge()), ("cider", Cider())]:
        score, scores = scorer.compute_score(gts, res)
        summary[name], per_image[name] = float(score), [float(s) for s in scores]

    summary.update(caption_statistics([res[i][0] for i in range(len(generated))], train_captions))
    return summary, per_image


def caption_statistics(generated, train_captions=None):
    """vocab_used, mean_length and (with train_captions) copied. `generated` must be words_of() text."""
    words = [caption.split() for caption in generated]
    stats = {"vocab_used": len({w for caption in words for w in caption}),
             "mean_length": float(np.mean([len(caption) for caption in words]))}
    if train_captions is not None:
        seen = {words_of(c) for c in train_captions}
        stats["copied"] = float(np.mean([caption in seen for caption in generated]))
    return stats


@torch.no_grad()
def generate_captions(model, features, vocab, max_len, device, method="greedy", beam_size=3,
                      batch_size=64, return_attention=False):
    """Caption every image of a features tensor [N, R, C] (cached, so no images needed).

    Returns the list of N captions (text). With return_attention, also a list of N attention
    tensors [words + <eos>, R] (LSTM only; None for the Transformer).
    """
    model.eval()
    captions, attentions = [], []
    for start in range(0, len(features), batch_size):
        batch = features[start:start + batch_size].float().to(device)
        ids, attention = model.generate(batch, max_len, method=method, beam_size=beam_size)
        for row, ids_row in enumerate(ids.tolist()):
            captions.append(vocab.decode(ids_row))
            if return_attention:
                n = len(captions[-1].split()) + 1                     # the words and the <eos>
                attentions.append(None if attention is None else attention[row, :n].cpu())
    return (captions, attentions) if return_attention else captions
