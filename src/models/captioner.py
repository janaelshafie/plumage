"""Caption decoders. Both read the 49 image regions from the frozen encoder and write the caption word by word.

Both have the same interface, so the trainer, the metrics and `predict` work with either:
    forward(features, captions_in) -> logits [B, T, vocab_size]
        features:    [B, 49, C]  cached encoder features (C = 2048 for ResNet-50, 512 for the scratch CNN)
        captions_in: [B, T]      <bos> w1 ... wn   (teacher forcing: the REAL previous words are the input)
        logits[:, t] are the scores for the word that comes after captions_in[:, t].
    generate(features, max_len, method="greedy", beam_size=3) -> (ids [B, L], attention [B, L, 49] or None)
        greedy: start from <bos>, feed back the most likely word, stop at <eos> or max_len.
        beam:   keep the beam_size best partial captions at every step (see beam_search below).
        ids hold the words and the <eos>, then <pad>. Call model.eval() first.
        attention: for the LSTM, the weight on each of the 49 regions for every generated word
        (Step 5 plots it); the Transformer returns None.
"""

import math

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from src.data.captions import BOS, EOS, PAD, Vocabulary

# Size of the feature vector of each encoder (the 512 of the scratch CNN, the 2048 of ResNet-50).
ENCODER_DIMS = {"resnet50": 2048, "scratch_cnn": 512}


class FeatureProjection(nn.Module):
    """Linear layer from the encoder size (2048) to the decoder size, so any encoder can be plugged in."""

    def __init__(self, feature_dim, d_model):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(feature_dim, d_model), nn.LayerNorm(d_model))

    def forward(self, features):
        return self.layer(features)


def block_special_words(logits):
    """Generation can never write <pad> or <bos>. Changes `logits` in place."""
    logits[:, PAD] = float("-inf")
    logits[:, BOS] = float("-inf")
    return logits


# ----------------------------------------------------------------------------------------------
# Beam search (Step 5), shared by both decoders
# ----------------------------------------------------------------------------------------------

def beam_search(step, state, beam_size, max_len, length_penalty=1.0):
    """Beam search for ONE image.

    Greedy decoding commits to the best word at every step and can never take it back. Beam search
    keeps the `beam_size` best partial captions ("beams") instead: at each step every beam is
    extended by every word, and only the beam_size best of all those candidates survive.
    A beam's score is the sum of the log-probabilities of its words.

    A candidate that ends with <eos> is finished and leaves the beam, so the beam gets one smaller
    (as in the Show, Attend and Tell code). Search stops when beam_size captions are finished or
    after max_len words + <eos>.

    Length normalization: every word adds a negative log-probability, so a raw sum always prefers
    SHORT captions. Finished captions are compared by score / length ** length_penalty instead
    (1.0 = average log-probability per word, 0 = raw sum).

    step(words [n], state) -> (log_probs [n, V], attention [n, R] or None, new state):
        runs the decoder one word further for n beams at once. state is a tuple of tensors whose
        first dimension is the beam; this function picks rows of them when beams are kept or copied.
    state: the decoder's starting state for this image (first dimension 1).
    Returns (ids [L] with the <eos> at the end if one was written, attention [L, R] or None).
    """
    device = state[0].device
    words = torch.full((1,), BOS, dtype=torch.long, device=device)    # input word of each live beam
    scores = torch.zeros(1, device=device)                            # sum of log-probabilities
    sequences = torch.zeros(1, 0, dtype=torch.long, device=device)    # words written so far
    alphas = None                                                     # attention so far [n, t, R]
    finished = []                                                     # (normalized score, ids, attention)

    for _ in range(max_len + 1):                                      # max_len words, then <eos>
        log_probs, alpha, state = step(words, state)
        vocab_size = log_probs.size(1)
        # Score of every (beam, next word) pair, flattened: index = beam * vocab_size + word.
        candidates = (scores.unsqueeze(1) + log_probs).flatten()
        k = beam_size - len(finished)
        scores, best = candidates.topk(k)
        beam, words = best // vocab_size, best % vocab_size

        # Keep the chosen beams (a beam can be copied several times, with different next words).
        sequences = torch.cat([sequences[beam], words.unsqueeze(1)], dim=1)
        state = tuple(s[beam] for s in state)
        if alpha is not None:
            new_alpha = alpha[beam].unsqueeze(1)
            alphas = new_alpha if alphas is None else torch.cat([alphas[beam], new_alpha], dim=1)

        done = words == EOS
        for i in done.nonzero().flatten().tolist():
            length = sequences.size(1)                                # words + the <eos>
            finished.append((scores[i].item() / length ** length_penalty, sequences[i],
                             None if alphas is None else alphas[i]))
        if len(finished) == beam_size or done.all():
            break
        keep = ~done
        words, scores, sequences = words[keep], scores[keep], sequences[keep]
        state = tuple(s[keep] for s in state)
        if alphas is not None:
            alphas = alphas[keep]
    else:
        # max_len + 1 words and still no <eos>: the live beams count as finished as they are.
        for i in range(len(sequences)):
            finished.append((scores[i].item() / sequences.size(1) ** length_penalty, sequences[i],
                             None if alphas is None else alphas[i]))

    _, ids, attention = max(finished, key=lambda f: f[0])
    return ids, attention


def beam_search_batch(features, start, step, beam_size, max_len):
    """Beam search image by image (simpler than searching a whole batch at once, and fast enough:
    a caption is at most 26 steps). start(features [1, R, C]) -> the starting state of one image.
    Returns (ids [B, L] padded with <pad>, attention [B, L, R] padded with 0, or None)."""
    results = [beam_search(step, start(features[i:i + 1]), beam_size, max_len) for i in range(len(features))]
    ids = pad_sequence([ids for ids, _ in results], batch_first=True, padding_value=PAD)
    if results[0][1] is None:
        return ids, None
    return ids, pad_sequence([attention for _, attention in results], batch_first=True)


# ----------------------------------------------------------------------------------------------
# 1) LSTM with soft attention ("Show, Attend and Tell", Xu et al. 2015)
# ----------------------------------------------------------------------------------------------

class SoftAttention(nn.Module):
    """Looks at the 49 regions and decides how much each one matters for the NEXT word.

    score(region) = v . tanh(W_region * region + W_hidden * h)    ->  softmax over the 49 regions
    context       = sum of regions weighted by those attention weights
    """

    def __init__(self, feature_dim, hidden_dim, attention_dim):
        super().__init__()
        self.feature_layer = nn.Linear(feature_dim, attention_dim)
        self.hidden_layer = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, features, projected, hidden):
        # features [B, R, D]; projected = feature_layer(features), computed once per image; hidden [B, H]
        energy = torch.tanh(projected + self.hidden_layer(hidden).unsqueeze(1))    # [B, R, A]
        alpha = self.score(energy).squeeze(2).softmax(dim=1)                       # [B, R], sums to 1
        context = (alpha.unsqueeze(2) * features).sum(dim=1)                       # [B, D]
        return context, alpha


class LSTMAttentionDecoder(nn.Module):
    """At every step: attention over the regions -> LSTM cell -> scores for the next word.

    The LSTM starts from the average of the regions (the whole image). At each step its input is the
    previous word plus the attended context, and a gate (as in the paper) decides how much of the
    context to let in.
    """

    def __init__(self, vocab_size, feature_dim, d_model=512, embed_dim=512, hidden_dim=512,
                 attention_dim=512, dropout=0.3):
        super().__init__()
        self.feature_proj = FeatureProjection(feature_dim, d_model)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.attention = SoftAttention(d_model, hidden_dim, attention_dim)
        self.gate = nn.Linear(hidden_dim, d_model)
        self.lstm = nn.LSTMCell(embed_dim + d_model, hidden_dim)
        self.init_h = nn.Linear(d_model, hidden_dim)
        self.init_c = nn.Linear(d_model, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def start(self, features):
        """Project the features and build the starting state. Returns (features, projected, (h, c))."""
        features = self.feature_proj(features)
        projected = self.attention.feature_layer(features)
        mean = features.mean(dim=1)
        return features, projected, (torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean)))

    def step(self, features, projected, word_ids, state):
        """One word: returns (logits [B, V], alpha [B, R], new state)."""
        h, c = state
        context, alpha = self.attention(features, projected, h)
        context = torch.sigmoid(self.gate(h)) * context
        h, c = self.lstm(torch.cat([self.embedding(word_ids), context], dim=1), (h, c))
        return self.out(self.dropout(h)), alpha, (h, c)

    def forward(self, features, captions_in, return_attention=False):
        features, projected, state = self.start(features)
        all_logits, all_alphas = [], []
        for t in range(captions_in.size(1)):
            logits, alpha, state = self.step(features, projected, captions_in[:, t], state)
            all_logits.append(logits)
            all_alphas.append(alpha)
        logits = torch.stack(all_logits, dim=1)                                    # [B, T, V]
        if return_attention:
            return logits, torch.stack(all_alphas, dim=1)                          # [B, T, R]
        return logits

    # Beam search reads the state as one tuple of tensors, the beam in the first dimension.
    def beam_start(self, features):
        features, projected, (h, c) = self.start(features)
        return features, projected, h, c

    def beam_step(self, words, state):
        features, projected, h, c = state
        logits, alpha, (h, c) = self.step(features, projected, words, (h, c))
        return block_special_words(logits).log_softmax(dim=1), alpha, (features, projected, h, c)

    @torch.no_grad()
    def generate(self, features, max_len, method="greedy", beam_size=3):
        if method == "beam":
            return beam_search_batch(features, self.beam_start, self.beam_step, beam_size, max_len)
        if method != "greedy":
            raise ValueError(f"Unknown decoding method: {method}")
        features, projected, state = self.start(features)
        batch = features.size(0)
        words = torch.full((batch,), BOS, dtype=torch.long, device=features.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=features.device)

        ids, alphas = [], []
        for _ in range(max_len + 1):                 # max_len words, then <eos>
            logits, alpha, state = self.step(features, projected, words, state)
            words = block_special_words(logits).argmax(dim=1)
            words = words.masked_fill(finished, PAD)                               # done captions get <pad>
            ids.append(words)
            alphas.append(alpha)
            finished = finished | (words == EOS)
            if finished.all():
                break
        return torch.stack(ids, dim=1), torch.stack(alphas, dim=1)


# ----------------------------------------------------------------------------------------------
# 2) Transformer decoder ("Attention Is All You Need", Vaswani et al. 2017)
# ----------------------------------------------------------------------------------------------

class TransformerCaptionDecoder(nn.Module):
    """Each layer: masked self-attention over the words, cross-attention over the 49 regions, feed-forward.

    "Masked" = a word can only look at the words before it (otherwise it could copy the answer during
    teacher forcing). Word positions are learned embeddings. The 49 regions also get a learned position
    embedding, so the decoder knows which region is top-left, center, etc.
    """

    def __init__(self, vocab_size, feature_dim, num_regions=49, d_model=512, num_layers=3, num_heads=8,
                 ff_dim=2048, dropout=0.1, max_positions=27):
        super().__init__()
        self.num_regions = num_regions
        self.scale = math.sqrt(d_model)
        self.feature_proj = FeatureProjection(feature_dim, d_model)
        self.region_position = nn.Parameter(torch.randn(1, num_regions, d_model) * 0.02)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.position = nn.Embedding(max_positions, d_model)
        layer = nn.TransformerDecoderLayer(d_model, num_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, vocab_size)

    def encode_features(self, features):
        if features.size(1) != self.num_regions:
            raise ValueError(f"expected {self.num_regions} regions, got {features.size(1)}")
        return self.feature_proj(features) + self.region_position                 # [B, R, d_model]

    def decode(self, memory, captions_in):
        """memory: projected regions [B, R, d_model]; returns logits [B, T, V]."""
        steps = captions_in.size(1)
        positions = torch.arange(steps, device=captions_in.device)
        x = self.dropout(self.embedding(captions_in) * self.scale + self.position(positions))
        # True above the diagonal = "not allowed to look": word t sees words 0..t only.
        mask = torch.triu(torch.ones(steps, steps, dtype=torch.bool, device=captions_in.device), diagonal=1)
        return self.out(self.decoder(x, memory, tgt_mask=mask))

    def forward(self, features, captions_in):
        return self.decode(self.encode_features(features), captions_in)

    # For beam search the state is (memory, words so far): like greedy, the whole prefix is re-run each step.
    def beam_start(self, features):
        memory = self.encode_features(features)
        return memory, torch.zeros(1, 0, dtype=torch.long, device=memory.device)

    def beam_step(self, words, state):
        memory, prefix = state
        prefix = torch.cat([prefix, words.unsqueeze(1)], dim=1)                   # starts with <bos>
        logits = self.decode(memory, prefix)[:, -1]
        return block_special_words(logits).log_softmax(dim=1), None, (memory, prefix)

    @torch.no_grad()
    def generate(self, features, max_len, method="greedy", beam_size=3):
        if method == "beam":
            return beam_search_batch(features, self.beam_start, self.beam_step, beam_size, max_len)
        if method != "greedy":
            raise ValueError(f"Unknown decoding method: {method}")
        memory = self.encode_features(features)
        batch = memory.size(0)
        ids = torch.full((batch, 1), BOS, dtype=torch.long, device=memory.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=memory.device)

        # No cache of earlier steps: the whole prefix is run again at every step. Captions are
        # short (at most 26 steps), so this is fast enough and much simpler.
        for _ in range(max_len + 1):
            logits = self.decode(memory, ids)[:, -1]                               # scores for the next word
            words = block_special_words(logits).argmax(dim=1).masked_fill(finished, PAD)
            ids = torch.cat([ids, words.unsqueeze(1)], dim=1)
            finished = finished | (words == EOS)
            if finished.all():
                break
        return ids[:, 1:], None                                                    # drop the <bos>


def build_captioner(cfg, vocab_size=None, feature_dim=None):
    """Create the decoder named in `model.decoder` of the config (lstm_attention or transformer).

    vocab_size and feature_dim are worked out from the config when not given, so `predict`
    can rebuild a decoder from a checkpoint's config alone.
    """
    model_cfg = cfg["model"]
    if vocab_size is None:
        vocab_size = len(Vocabulary.load(cfg["captions"]["vocab_path"]))
    if feature_dim is None:
        feature_dim = ENCODER_DIMS[model_cfg["encoder"]]

    name = model_cfg["decoder"]
    d_model = model_cfg.get("d_model", 512)
    dropout = model_cfg.get("dropout", 0.3)
    if name == "lstm_attention":
        return LSTMAttentionDecoder(
            vocab_size, feature_dim, d_model=d_model,
            embed_dim=model_cfg.get("embed_dim", 512), hidden_dim=model_cfg.get("hidden_dim", 512),
            attention_dim=model_cfg.get("attention_dim", 512), dropout=dropout)
    if name == "transformer":
        return TransformerCaptionDecoder(
            vocab_size, feature_dim,
            num_regions=(cfg["data"]["image_size"] // 32) ** 2,      # both encoders shrink the image 32 times
            d_model=d_model, num_layers=model_cfg.get("num_layers", 3),
            num_heads=model_cfg.get("num_heads", 8), ff_dim=model_cfg.get("ff_dim", 2048),
            dropout=dropout, max_positions=cfg["captions"]["max_len"] + 2)   # <bos> + max_len words + <eos>
    raise ValueError(f"Unknown decoder: {name}")


def load_captioner(path, device):
    """Rebuild a trained decoder from a checkpoint saved by train_model(). Returns (model, cfg).

    The checkpoint holds only the decoder and its config; the encoder comes from
    cfg["model"]["encoder_checkpoint"] (see load_frozen_encoder in feature_cache.py).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)   # our own file: holds the config dict
    cfg = checkpoint["config"]
    model = build_captioner(cfg)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), cfg
