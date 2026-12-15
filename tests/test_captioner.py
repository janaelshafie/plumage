"""Caption decoders, cached features and the captioning task (Step 4); no dataset or checkpoint needed."""

import mlflow
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.captions import BOS, EOS, PAD, Vocabulary, collate_captions
from src.models.captioner import beam_search, build_captioner
from src.models.feature_cache import CachedCaptionDataset
from src.training.tasks import CaptioningTask
from src.training.trainer import train_model
from src.utils.config import load_config

CAPTIONS = ["this bird has a red head", "a small bird with a red belly", "this bird has a blue head"]
FEATURE_DIM = 32     # small, so the tests are fast (ResNet-50 really gives 2048)
DECODERS = ["lstm_attention", "transformer"]


def make_cfg(decoder):
    name = "cap_lstm_attention" if decoder == "lstm_attention" else "cap_transformer"
    cfg = load_config(f"configs/{name}.yaml")
    cfg["model"].update(d_model=32, embed_dim=32, hidden_dim=32, attention_dim=32, ff_dim=64, num_heads=4)
    return cfg


@pytest.fixture
def vocab():
    return Vocabulary.build(CAPTIONS, min_freq=1)


def fake_data(n=6):
    return {"features": torch.randn(n, 49, FEATURE_DIM).half(), "captions": [list(CAPTIONS) for _ in range(n)]}


@pytest.mark.parametrize("decoder", DECODERS)
def test_forward_shape(decoder, vocab):
    model = build_captioner(make_cfg(decoder), len(vocab), FEATURE_DIM)
    captions_in = torch.randint(4, len(vocab), (3, 7))
    assert model(torch.randn(3, 49, FEATURE_DIM), captions_in).shape == (3, 7, len(vocab))


@pytest.mark.parametrize("decoder", DECODERS)
def test_generate_greedy(decoder, vocab):
    model = build_captioner(make_cfg(decoder), len(vocab), FEATURE_DIM).eval()
    ids, attention = model.generate(torch.randn(3, 49, FEATURE_DIM), max_len=8)
    assert ids.shape[0] == 3 and 1 <= ids.shape[1] <= 9           # at most max_len words + <eos>
    assert not (ids == BOS).any()                                  # <bos> is never generated
    for row in ids.tolist():
        if EOS in row:                                             # nothing but <pad> after <eos>
            assert all(i == PAD for i in row[row.index(EOS) + 1:])
    if decoder == "lstm_attention":
        assert attention.shape == (3, ids.shape[1], 49)
        assert torch.allclose(attention.sum(dim=2), torch.ones(3, ids.shape[1]), atol=1e-4)
    else:
        assert attention is None


@pytest.mark.parametrize("decoder", DECODERS)
def test_beam_search_output(decoder, vocab):
    """Same format as greedy: words, <eos>, then <pad>; the LSTM's attention sums to 1 over the regions."""
    model = build_captioner(make_cfg(decoder), len(vocab), FEATURE_DIM).eval()
    ids, attention = model.generate(torch.randn(3, 49, FEATURE_DIM), max_len=8, method="beam", beam_size=3)
    assert ids.shape[0] == 3 and 1 <= ids.shape[1] <= 9
    assert not (ids == BOS).any()
    for row in ids.tolist():
        if EOS in row:
            assert all(i == PAD for i in row[row.index(EOS) + 1:])
    if decoder == "lstm_attention":
        assert attention.shape == (3, ids.shape[1], 49)
        real = ids != PAD                                          # padded steps have no attention
        assert torch.allclose(attention.sum(dim=2)[real], torch.ones(int(real.sum())), atol=1e-4)
    else:
        assert attention is None


@pytest.mark.parametrize("decoder", DECODERS)
def test_beam_size_1_is_greedy(decoder, vocab):
    """With one beam, beam search keeps only the best word at every step: exactly greedy decoding."""
    torch.manual_seed(0)
    model = build_captioner(make_cfg(decoder), len(vocab), FEATURE_DIM).eval()
    features = torch.randn(4, 49, FEATURE_DIM)
    greedy, _ = model.generate(features, max_len=8)
    beam, _ = model.generate(features, max_len=8, method="beam", beam_size=1)
    assert torch.equal(greedy, beam)


def test_beam_search_finds_what_greedy_misses():
    """Toy decoder over the words {<eos>, A, B}, with fixed probabilities:
         step 1: A 0.6, B 0.4
         after A: A 0.4, B 0.3, <eos> 0.3 (unsure)       after B: <eos> 0.9 (sure)
    Greedy takes A (0.6) and ends with a worse caption. Beam search (2 beams) keeps B and finds
    "B <eos>": 0.4 x 0.9 = 0.36, better than any caption that starts with A."""
    A, B = 4, 5
    def probs(**p):
        row = torch.full((6,), 1e-9)
        for word, value in p.items():
            row[{"A": A, "B": B, "eos": EOS}[word]] = value
        return row.log()

    def step(words, state):
        (prefix,) = state
        prefix = torch.cat([prefix, words.unsqueeze(1)], dim=1)
        rows = []
        for seq in prefix.tolist():
            if len(seq) == 1:
                rows.append(probs(A=0.6, B=0.4))
            elif seq[1] == A:
                rows.append(probs(A=0.4, B=0.3, eos=0.3))
            else:
                rows.append(probs(eos=0.9, A=0.1))
        return torch.stack(rows), None, (prefix,)

    start = (torch.zeros(1, 0, dtype=torch.long),)
    greedy, _ = beam_search(step, start, beam_size=1, max_len=3, length_penalty=0)
    beam, _ = beam_search(step, start, beam_size=2, max_len=3, length_penalty=0)
    assert greedy[0].item() == A
    assert beam.tolist() == [B, EOS]


@pytest.mark.parametrize("decoder", DECODERS)
def test_decoder_cannot_see_future_words(decoder, vocab):
    """Teacher forcing must not leak: changing a LATER input word can't change the scores of earlier positions."""
    model = build_captioner(make_cfg(decoder), len(vocab), FEATURE_DIM).eval()
    features = torch.randn(2, 49, FEATURE_DIM)
    a = torch.randint(4, len(vocab), (2, 6))
    b = a.clone()
    b[:, 4:] = 4 + (b[:, 4:] - 3) % (len(vocab) - 4)             # a different word from position 4 on
    with torch.no_grad():
        out_a, out_b = model(features, a), model(features, b)
    assert torch.allclose(out_a[:, :4], out_b[:, :4], atol=1e-5)
    assert not torch.allclose(out_a[:, 4:], out_b[:, 4:], atol=1e-5)


def test_cached_dataset_modes(vocab):
    data = fake_data(4)
    train = CachedCaptionDataset(data, vocab, "train", max_len=25)
    features, captions = next(iter(DataLoader(train, batch_size=4, collate_fn=collate_captions)))
    assert features.shape == (4, 49, FEATURE_DIM) and features.dtype == torch.float32
    assert captions.dim() == 2 and (captions[:, 0] == BOS).all() and ((captions == EOS).sum(dim=1) == 1).all()

    val = CachedCaptionDataset(data, vocab, "val", max_len=25)
    assert len(val) == 4 * 3                                     # every (image, caption) pair
    assert torch.equal(val[5][1], val[5][1])                     # always the same caption

    evaluation = CachedCaptionDataset(data, vocab, "eval", max_len=25)
    assert len(evaluation) == 4 and evaluation[0][1] == CAPTIONS


@pytest.mark.parametrize("decoder", DECODERS)
def test_captioning_task_loss(decoder, vocab):
    model = build_captioner(make_cfg(decoder), len(vocab), FEATURE_DIM)
    task = CaptioningTask(vocab, max_len=25)
    batch = (torch.randn(2, 49, FEATURE_DIM), torch.tensor([[BOS, 5, 6, EOS, PAD], [BOS, 5, 7, 8, EOS]]))
    loss, sums, n = task.compute_loss(model, batch, torch.device("cpu"))
    assert n == 3 + 4                                            # real target words only, <pad> not counted
    assert torch.isfinite(loss) and sums["loss"] / n > 0
    loss.backward()
    assert model.out.weight.grad is not None                     # the loss reaches the decoder


@pytest.mark.parametrize("decoder", DECODERS)
def test_captioning_trains_one_epoch(decoder, vocab, tmp_path, monkeypatch):
    """The shared trainer trains a decoder, clips gradients, logs sample captions and saves a checkpoint."""
    cfg = make_cfg(decoder)
    cfg["train"].update(epochs=1, checkpoint_dir=str(tmp_path), amp=False)
    model = build_captioner(cfg, len(vocab), FEATURE_DIM)
    data = fake_data(6)
    train_loader = DataLoader(CachedCaptionDataset(data, vocab, "train", 25), batch_size=3, collate_fn=collate_captions)
    val_loader = DataLoader(CachedCaptionDataset(data, vocab, "val", 25), batch_size=6, collate_fn=collate_captions)

    monkeypatch.chdir(tmp_path)   # MLflow writes its files here, not into the repo
    try:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.start_run()
        history, path = train_model(model, train_loader, val_loader, cfg, "test", task=CaptioningTask(vocab, 25))
    finally:
        mlflow.end_run()
    assert sorted(history) == ["train_acc", "train_loss", "val_acc", "val_bleu4", "val_loss"]
    assert 0 <= history["val_bleu4"][0] <= 1
    assert torch.load(path, weights_only=False)["epoch"] == 1


def test_captioning_task_can_pick_the_best_model_by_bleu4(vocab):
    assert (CaptioningTask(vocab, 25).monitor, CaptioningTask(vocab, 25).mode) == ("loss", "min")
    task = CaptioningTask(vocab, 25, monitor="bleu4")
    assert (task.monitor, task.mode) == ("bleu4", "max")


def test_caption_configs_load():
    for name, decoder in [("cap_lstm_attention", "lstm_attention"), ("cap_transformer", "transformer")]:
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg["model"]["decoder"] == decoder and cfg["model"]["freeze_encoder"] is True
        assert cfg["tracking"]["experiment"] == "plumage-milestone2"
        assert build_captioner(cfg, vocab_size=100, feature_dim=2048) is not None


def test_scratch_features_experiment_config():
    """Same decoder and training as the ResNet-50 run; only the encoder (and so the cache file) changes."""
    from src.models.feature_cache import feature_path
    resnet = load_config("configs/cap_lstm_attention.yaml")
    scratch = load_config("configs/cap_lstm_attention_scratch.yaml")
    assert scratch["model"]["encoder"] == "scratch_cnn" and scratch["model"]["decoder"] == "lstm_attention"
    assert scratch["train"] == resnet["train"]
    assert feature_path(scratch, "train") != feature_path(resnet, "train")
    model = build_captioner(scratch, vocab_size=100)
    assert model(torch.randn(2, 49, 512), torch.randint(4, 100, (2, 5))).shape == (2, 5, 100)
