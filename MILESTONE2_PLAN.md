# Milestone 2 Implementation Plan

**CSE 485 / 488 – From Pixels to Language**
**Scope:** Image colorization (Task 2.1) and image captioning (Task 2.2), plus the final report, demo video and submission
**Due:** Friday 18 December 2026 (LMS). Discussions start Saturday 19 December.

Five people, five steps. Owners were assigned with a random shuffle (`random.shuffle`), and each step is about the same amount of work.

Unlike Milestone 1, this is **not one chain**. Colorization and captioning don't depend on each other, so after the shared foundation (Step 1) the work splits into two **parallel tracks**:

```
                    ┌─ Track A (colorization): Step 2 Habiba ─► Step 3 Jana ──┐
Step 1 Mohamed ────────┤                                                             ├─► Integration (Mohamed) ─► Submit
(foundation)        └─ Track B (captioning):   Step 4 Nouran  ─► Step 5 Abdallah ──┘
```

---

## Progress tracker

> Update this table in your **final commit** of your step. Change your status to `✅ Done`, fill in the date, and set the next person in your track to `🔵 In progress`.

| # | Owner | Step | Track | Planned | Status | Finished on |
|---|-------|------|-------|---------|--------|-------------|
| 1 | Mohamed | Milestone 2 foundation: data, vocab, generic trainer, CLI registry | Shared | Sat 5 – Sun 6 Dec | ✅ Done | Thu 10 Dec |
| 2 | Habiba | Colorization model and training | A | Mon 7 – Thu 10 Dec | ✅ Done | Sun 13 Dec |
| 3 | Jana | Colorization evaluation, experiments, benchmark, predict | A | Fri 11 – Tue 15 Dec | ✅ Done | Mon 14 Dec |
| 4 | Nouran | Caption decoders and training | B | Mon 7 – Thu 10 Dec | ✅ Done | Sun 13 Dec |
| 5 | Abdallah | Caption decoding, evaluation, benchmark, predict | B | Fri 11 – Tue 15 Dec | ✅ Done | Tue 15 Dec |
| 6 | Mohamed | Integration: `demo` command, README, final report, fresh-clone check | Shared | Wed 16 – Thu 17 Dec | 🔵 In progress | |
| – | Everyone | Demo video, rehearsal, LMS submission | – | Fri 18 Dec | ⬜ Not started | |

**Baton is currently with:** Mohamed (Step 6). Both tracks are done.

---

## Rules for every step

All the Milestone 1 rules still apply:

- **Pull first.** `git pull` on `main` before you start. Work on a branch named `m2-stepN-yourname` (e.g. `m2-step2-habiba`).
- **Commit from your own account,** small and often. Several meaningful commits per person, never one big upload at the end.
- **Open a PR; the previous person in your track reviews it.** Step 1 is reviewed by Habiba and Nouran. Step 2 is reviewed by Jana, Step 4 by Abdallah, and Steps 3 and 5 by Mohamed. Reviewing is how everyone learns the whole project for the individual discussion (35% of the grade).
- **No final logic in notebooks.** Explore in `notebooks/`, but anything kept moves into `src/` and runs through the CLI.
- **Log every run** in MLflow under the experiment `plumage-milestone2`. Never commit checkpoints, cached features or data. Checkpoints go to the team Google Drive folder.
- **Write report notes** in `docs/report_notes.md` under a `## Milestone 2` heading: what you did, why, and **what failed** (the report is graded on honesty too).
- **Don't break Milestone 1.** `python -m pytest` and the classification commands in the README must still work after your PR.
- **Use the "Before your turn" time.** Steps 3 and 5 can write and unit-test their metric code before the models are trained.

---

## Shared decisions (agreed before Step 1)

These are fixed so the two tracks don't have to coordinate:

| Topic | Decision | Why |
|---|---|---|
| Backbone | Our Milestone 1 encoders, loaded from their checkpoints: fine-tuned ResNet-50 (`cls_resnet50_finetune_best.pt`) as the main one, the scratch CNN (`scratch_cnn-baseline_best.pt`) for comparison | The brief says the same encoder is the backbone of all three tasks |
| Splits | Same as Milestone 1: train 5,389 / val 600 / test 5,794, same `val_indices.json` and duplicate exclusions | Fair comparison across tasks; test is never used for tuning or early stopping |
| Image size | 224 × 224 (eval: resize 256, center crop 224) | Matches the encoder's training |
| Colorization color space | CIE **Lab**: input is L (lightness), target is ab (the two color channels) | The network only has to predict color, not brightness, and L is exactly the grayscale image |
| Colorization augmentation | Random crop and horizontal flip only. **No color jitter** | Jitter would change the target colors |
| Caption vocabulary | Built from **train** captions only (cleaned with `clean_captions()`), words with frequency < 5 → `<unk>`. Saved to `configs/vocab.json` and committed | The EDA showed rare words are mostly typos. Committing the vocab lets `predict` work without the dataset |
| Caption encoder | **Frozen** (the brief requires it), so its features can be computed once and cached | Training the decoder on cached features is many times faster on a T4 |

---

## Step 1 — Mohamed: Milestone 2 foundation

**When:** Sat 5 – Sun 6 Dec
**Goal:** Build everything both tracks need so Habiba and Nouran can start on Monday without touching shared files: the two datasets, the vocabulary, a task-agnostic trainer, an encoder loader and the CLI wiring.

### Checklist
- [x] Add `scikit-image` (Lab conversion, SSIM), `nltk`, `pycocoevalcap` and `transformers` (for the BLIP benchmark in Step 5) to `requirements.txt`.
- [x] `src/data/color.py`:
  - `rgb_to_lab(img)` / `lab_to_rgb(L, ab)` helpers.
  - `ColorizationDataset(hf_data, indices, transform)` returning `(L, ab)`: `L` is `[1, H, W]` scaled to `[0, 1]` (L / 100), `ab` is `[2, H, W]` scaled to about `[-1, 1]` (ab / 128).
  - Geometric-only transforms (`get_color_transforms(cfg, train)`).
- [x] `src/data/captions.py`:
  - `Vocabulary` with `build(captions, min_freq)`, `encode(caption) -> ids`, `decode(ids) -> text`, `save(path)` / `load(path)`. Special tokens `<pad>=0, <bos>, <eos>, <unk>`.
  - Build it from the train split and commit `configs/vocab.json`. Pick `max_len` from the caption length plot in the EDA (e.g. the 95th percentile) and put it in the config.
  - `CaptionDataset(hf_data, indices, transform, vocab, mode)`: in `train` mode return `(image, one random caption out of 10)` so each epoch sees different captions; in `eval` mode return `(image, all reference captions)`.
  - `collate_captions(batch)` that pads to the longest caption in the batch.
- [x] `load_encoder_from_checkpoint(path)` in `src/models/encoders.py`: rebuilds a Milestone 1 classifier with `build_model(checkpoint["config"])`, loads the weights, and returns just the encoder. Both tracks use it.
- [x] Make `train_model()` task-agnostic: it receives a task object (Strategy pattern) with `compute_loss(model, batch)` and `val_metrics(model, loader)`, plus the config key to monitor for early stopping. Move today's classification logic into a `ClassificationTask` so classification behaves exactly as before.
- [x] CLI: a task registry (dict from task name to its build/train/predict functions) so Steps 2–5 only add functions and never edit the `if/else` in `cli.py`. Add `--task captioning` alias `caption` (the brief's example uses `caption`). Stub `colorization` and `captioning` with "not implemented yet".
- [x] `configs/base.yaml`: `tracking.experiment: plumage-milestone2`. Skeleton configs: `configs/color_resnet50_unet.yaml`, `configs/cap_lstm_attention.yaml`.
- [x] Tests: one batch from each new dataset has the right shapes; `vocab.decode(vocab.encode(c))` returns `c` for in-vocabulary captions; classification `train` still runs for 1 epoch.
- [x] Report notes: Lab color space, vocabulary choices (size, `<unk>` rate, `max_len`) and why.
- [x] Update the progress tracker and hand off to **both** Habiba and Nouran.

### Files
`requirements.txt`, `src/data/color.py`, `src/data/captions.py`, `src/models/encoders.py`, `src/training/trainer.py`, `src/training/tasks.py`, `src/cli.py`, `configs/base.yaml`, `configs/vocab.json`, `tests/`

### Example commits
```
add Lab conversion and colorization dataset
add vocabulary and caption dataset
commit train vocabulary
load an encoder from a Milestone 1 checkpoint
make the trainer task-agnostic
add task registry to the CLI
```

### Ready to hand off when
- `python -m pytest` passes, including the old Milestone 1 tests
- A batch from `ColorizationDataset` is `[B,1,224,224]` + `[B,2,224,224]`
- A batch from `CaptionDataset` is `[B,3,224,224]` + `[B,T]` padded ids
- `load_encoder_from_checkpoint("outputs/checkpoints/cls_resnet50_finetune_best.pt")` returns a working ResNet-50 encoder

---

## Step 2 — Habiba: Colorization model and training (Track A)

**When:** Mon 7 – Thu 10 Dec
**Before your turn:** Read the U-Net paper (Ronneberger et al., 2015) and section 3 of "Colorful Image Colorization" (Zhang et al., 2016) on why L2 loss gives grey/sepia results. Look at `ResNet50Encoder` in `src/models/encoders.py`.
**Goal:** Build a U-Net whose encoder is our Milestone 1 encoder, train it on gray → color, and produce the checkpoints Jana will evaluate.

### Checklist
- [ ] Add `forward_skips(x)` to both encoders: returns the feature maps at every resolution (for ResNet-50: stem 112², `layer1` 56², `layer2` 28², `layer3` 14², `layer4` 7²; for the scratch CNN: the output of each block). Keep the existing methods unchanged.
- [ ] `src/models/colorizer.py`: `UNetColorizer(encoder, freeze_encoder)`.
  - Input: L repeated to 3 channels and normalized the way the encoder expects (ImageNet stats for ResNet-50, CUB stats for the scratch CNN).
  - Decoder: at each level, upsample ×2, concatenate the skip connection, then two `Conv-BN-ReLU`. Last layer: `1×1 conv → 2 channels → tanh` (ab in `[-1, 1]`).
  - `build_colorizer(cfg)` that picks the encoder and its checkpoint from the config.
- [ ] `ColorizationTask` in `src/training/tasks.py`: L1 loss on ab (explain in the notes why L1 instead of L2), val metric = val L1 (Jana will add PSNR).
- [ ] Two-stage training for ResNet-50: a few epochs with the encoder frozen (only the decoder learns), then unfreeze with a 10× lower encoder learning rate. Put both stages in the config.
- [ ] Wire up: `python -m src.cli train --task colorization --config configs/color_resnet50_unet.yaml`. It saves `outputs/checkpoints/<config>_best.pt`, curves, and a small grid of val predictions every few epochs (to see if colors are coming out).
- [ ] **Train two models on a T4 (~20 epochs each):** ResNet-50 U-Net (`color_resnet50_unet.yaml`) and scratch-CNN U-Net (`color_scratch_unet.yaml`). Upload both checkpoints to Drive.
- [ ] Report notes: architecture diagram/table (channels and sizes at every level), loss choice, training settings, curves, and anything that didn't work.
- [ ] Update the progress tracker and hand off to Jana (checkpoint links + MLflow run names in the PR).

### Files
`src/models/encoders.py`, `src/models/colorizer.py`, `src/training/tasks.py`, `src/cli.py`, `configs/color_resnet50_unet.yaml`, `configs/color_scratch_unet.yaml`

### Example commits
```
add forward_skips to the encoders
add U-Net colorizer
add colorization task with L1 loss
add two-stage training (frozen then fine-tuned encoder)
add colorization train command
configs for ResNet-50 and scratch U-Nets
```

### Ready to hand off when
- Both checkpoints are on Drive and their configs are committed
- The val prediction grids show colors that are not just grey/brown

---

## Step 3 — Jana: Colorization evaluation, experiments, benchmark and predict (Track A)

**When:** Fri 11 – Tue 15 Dec
**Before your turn (Mon 7 – Thu 10):** Write and unit-test the metrics in `src/evaluation/color_metrics.py` on dummy tensors, and get the Zhang et al. pretrained colorizers (github.com/richzhang/colorization) running in a notebook on a few CUB images.
**Goal:** Measure colorization properly, run one extra experiment, compare against published open-source colorizers, and add `predict`.

### Checklist
- [x] `src/evaluation/color_metrics.py`, all on RGB images in `[0, 255]` after `lab_to_rgb`:
  - **PSNR** (pixel error on a log scale, higher is better), **SSIM** (structure similarity), **MAE**, and the **colorfulness** score (Hasler & Süsstrunk, 2003) to catch models that play safe with dull colors.
  - `evaluate_colorizer(model, loader)` returning all of them.
  - A **grayscale baseline**: the gray input used as the prediction. Any model must beat it.
- [x] Add PSNR to the validation metrics in `ColorizationTask` so MLflow shows it during training.
- [x] Evaluate Habiba's two checkpoints on the full test set. Table: model, PSNR, SSIM, MAE, colorfulness, params, training time.
- [x] One experiment: ResNet-50 U-Net with the **plain ImageNet** encoder vs **our CUB fine-tuned** encoder. Does Milestone 1 training help colorization? (This is the "what you learn in one task carries into the next" point from the brief.)
- [x] Figures in `docs/figures/`:
  - grid of `grayscale | ours | ground truth` (at least 8 birds)
  - best 5 and worst 5 test images by PSNR, with a short explanation of what goes wrong
  - mean PSNR per species (top and bottom 10): are bright species (e.g. cardinals, tanagers) harder than dull ones?
- [x] Benchmark (`docs/benchmark.md`, colorization section): run Zhang et al. ECCV16 and SIGGRAPH17 on the **same test images at the same size** with **the same metrics**. Explain the differences (they trained on 1.3M ImageNet images; their class-rebalanced loss makes colors brighter, which can lower PSNR).
- [x] `predict`: `python -m src.cli predict --task colorization --image bird.jpg --checkpoint outputs/checkpoints/color_resnet50_unet_best.pt` converts the image to gray, colorizes it, and saves `gray | colorized | original` to `outputs/predictions/`. It also works on a photo that is already grayscale.
- [x] Pick the final colorization model and write why.
- [x] Report notes: what each metric measures and what our scores mean, the experiment, the benchmark, and failures.
- [x] Update the progress tracker.

### Files
`src/evaluation/color_metrics.py`, `src/training/tasks.py`, `src/visualization/color_plots.py`, `src/cli.py`, `docs/benchmark.md`, `docs/figures/`

### Example commits
```
add PSNR, SSIM, MAE and colorfulness
add grayscale baseline
evaluate colorizers on the test set
compare ImageNet vs CUB-fine-tuned encoder
add colorization figures
benchmark against Zhang et al. colorizers
add colorization predict command
```

### Ready to hand off when
- The results table and the benchmark table are in the report notes and `docs/benchmark.md`
- `predict --task colorization` works on any image with only a checkpoint

---

## Step 4 — Nouran: Caption decoders and training (Track B)

**When:** Mon 7 – Thu 10 Dec
**Before your turn:** Read "Show, Attend and Tell" (Xu et al., 2015) and the decoder part of "Attention Is All You Need" (Vaswani et al., 2017). Look at `CaptionDataset` and `Vocabulary` once Mohamed pushes them.
**Goal:** Freeze the encoder, cache its features, train two autoregressive decoders, and generate captions with greedy decoding.

### Checklist
- [x] `src/models/feature_cache.py`: run the frozen encoder once over train/val/test and save the spatial features (`forward_features`, 7×7 = 49 regions × 2048 for ResNet-50) to `outputs/features/<encoder>_<split>.pt` in float16. Explain in the notes what we lose by caching (no image augmentation) and why it's acceptable for a frozen encoder.
- [x] `src/models/captioner.py`: two decoders with the **same interface** `forward(features, captions_in) -> logits` and `generate(features, max_len)`:
  - **LSTM with soft attention** (Show, Attend and Tell): at each word, attention weights over the 49 regions. Return the attention weights too (Abdallah will plot them).
  - **Transformer decoder** (e.g. 3 layers, 8 heads, d=512): masked self-attention over the words, cross-attention over the 49 regions, learned positional embeddings.
  - A linear layer that maps 2048-d features to the decoder size, so the encoder can be swapped (e.g. 512-d scratch CNN features).
  - `build_captioner(cfg)` picks the decoder by name.
- [x] `CaptioningTask` in `src/training/tasks.py`: teacher forcing (input `<bos> w1 … wn`, target `w1 … wn <eos>`), cross-entropy with `ignore_index=<pad>` and label smoothing 0.1, gradient clipping. Early stopping on val loss.
- [x] Greedy decoding in `generate()`: start from `<bos>`, feed back the most likely word, stop at `<eos>` or `max_len`.
- [x] Wire up: `python -m src.cli train --task captioning --config configs/cap_lstm_attention.yaml`. It caches features if they are missing, then trains. Log 5 sample val captions per epoch to MLflow as text.
- [x] **Train both decoders** (`cap_lstm_attention.yaml`, `cap_transformer.yaml`) on the ResNet-50 features. Upload both checkpoints and `vocab.json` (if changed) to Drive.
- [ ] Optional (tuning is optional in Milestone 2): a small grid over learning rate × dropout for the better decoder, reusing `src/training/tuning.py`.
- [x] Report notes: both architectures (diagram or table), training settings, curves, sample captions, what didn't work.
- [x] Update the progress tracker and hand off to Abdallah (checkpoint links + MLflow run names in the PR).

### Files
`src/models/feature_cache.py`, `src/models/captioner.py`, `src/training/tasks.py`, `src/cli.py`, `configs/cap_lstm_attention.yaml`, `configs/cap_transformer.yaml`

### Example commits
```
cache frozen encoder features
add LSTM decoder with soft attention
add Transformer caption decoder
add captioning task with teacher forcing
add greedy decoding
add captioning train command
```

### Ready to hand off when
- Both checkpoints are on Drive and their configs are committed
- Greedy captions on val images are readable sentences about the bird (colors, parts)

---

## Step 5 — Abdallah: Caption decoding, evaluation, benchmark and predict (Track B)

**When:** Fri 11 – Tue 15 Dec
**Before your turn (Mon 7 – Thu 10):** Write and unit-test `src/evaluation/caption_metrics.py` on hand-written captions, and get BLIP (`Salesforce/blip-image-captioning-base`) captioning a few CUB images in a notebook.
**Goal:** Add beam search, score both decoders with standard captioning metrics, explain them, benchmark against an open-source captioner, and add `predict`.

### Checklist
- [x] Beam search in `generate(features, max_len, method="beam", beam_size=k)` for both decoders, with length normalization.
- [x] `src/evaluation/caption_metrics.py`, scored against **all 10 reference captions** of each image:
  - **BLEU-1 to BLEU-4** (n-gram precision), **METEOR** (matches with synonyms/stems), **ROUGE-L** (longest common subsequence), **CIDEr** (consensus with the references, weighted by TF-IDF; the main metric in captioning papers). Use `pycocoevalcap` so our numbers are comparable to published ones.
  - Two extra numbers: vocabulary actually used, and % of generated captions copied word-for-word from train (shows if the model just memorizes).
- [x] Add val BLEU-4 to `CaptioningTask` so early stopping can use it.
- [x] Results table on the test set: {LSTM-attention, Transformer} × {greedy, beam 3, beam 5}.
- [x] One experiment: the best decoder on **scratch CNN** features vs **ResNet-50** features (re-run Nouran's feature cache with the scratch checkpoint). How much does a better encoder help captioning?
- [x] Figures in `docs/figures/`:
  - images with the generated caption next to 2–3 reference captions (good and bad cases)
  - attention maps of the LSTM decoder: one heatmap per generated word over the image (this is our captioning explainability, like Grad-CAM in Milestone 1)
- [x] Benchmark (`docs/benchmark.md`, captioning section): run BLIP-base zero-shot on the **same test images** with **the same metrics**, and cite any published CUB captioning scores you find. Explain the differences (BLIP is trained on millions of web images but never saw CUB's caption style, e.g. "this bird has a …").
- [x] `predict`: `python -m src.cli predict --task caption --image bird.jpg --checkpoint outputs/checkpoints/cap_lstm_attention_best.pt --beam 3` prints the caption (and with `--attention` saves the attention figure).
- [x] Pick the final captioning model and decoding method and write why.
- [x] Report notes: what each metric measures and what our scores mean, the experiment, the benchmark, and failures.
- [x] Update the progress tracker.

### Files
`src/models/captioner.py`, `src/evaluation/caption_metrics.py`, `src/training/tasks.py`, `src/visualization/caption_plots.py`, `src/cli.py`, `docs/benchmark.md`, `docs/figures/`

### Example commits
```
add beam search
add BLEU, METEOR, ROUGE-L and CIDEr
evaluate decoders with greedy and beam search
compare scratch vs ResNet-50 features for captioning
add caption and attention figures
benchmark against BLIP
add caption predict command
```

### Ready to hand off when
- The results table and the benchmark table are in the report notes and `docs/benchmark.md`
- `predict --task caption` works on any image with only a checkpoint and `configs/vocab.json`

---

## Step 6 — Mohamed: Integration and final report

**When:** Wed 16 – Thu 17 Dec
**Before your turn:** Review the PRs for Steps 3 and 5 as they come in, and draft the report outline (sections 1–13 of the brief) from `docs/milestone1_report.md`.
**Goal:** Turn the three tasks into one end-to-end system, make sure a stranger can reproduce it, and assemble the final report.

### Checklist
- [ ] `demo` command: `python -m src.cli demo --image bird.jpg` runs all three final models on one image and saves one figure: top-5 species + Grad-CAM, gray → colorized → original, and the generated caption. This is what the video shows.
- [ ] README: Milestone 2 results tables, every `train` / `predict` / `demo` command, and which Drive checkpoints go where.
- [ ] Clone the repo on a fresh Colab/Kaggle, install, download the checkpoints, and run every `predict` command and `demo`. Fix anything that breaks.
- [ ] Final report PDF covering both milestones (sections 1–13 of the brief): put everyone's report notes together, MLflow screenshots for each task, the final model choice per task, failures and limitations, and team contributions (who did which step in both milestones).
- [ ] Update the progress tracker.

### Files
`src/cli.py`, `README.md`, `docs/report/`, `docs/references.md`

### Example commits
```
add end-to-end demo command
update README with Milestone 2 commands and results
fix issues found on a fresh clone
add final report
```

---

## Friday 18 December — everyone

- [ ] Record the demo video (~3–5 min): Mohamed runs `demo`, then each person narrates ~1 minute on their own step.
- **Who presents colorization** (agreed in the team):
  - **Habiba:** the colorization model, including the final color-bins version: the U-Net, the two-stage training, and the color-bin output and rebalanced loss (`BinUNetColorizer`, `ColorBinsTask`, `src/data/color_bins.py`). Jana wrote the color-bins code in Step 3; Habiba presents it because it is her model with a different output and loss.
  - **Jana:** the evaluation: the metrics (PSNR, SSIM, MAE, colorfulness), the test results, the best/worst and per-species analysis, both experiments (ImageNet vs CUB encoder, L1 vs color bins), the benchmark against Zhang et al., the choice of the final model, and `predict`.
- [ ] Each person runs one README command on a fresh clone.
- [ ] **Discussion rehearsal:** each person explains one step from the *other* track for ~5 minutes (Habiba and Jana explain captioning, Nouran and Abdallah explain colorization, Mohamed explains both). The discussion is individual and covers the whole project.
- [ ] Mohamed uploads `TeamXX.zip` to the LMS: Drive link with all models, GitHub link, `README.md`, `requirements.txt`, report PDF, demo video.

---

## Handoff log

> Add one entry when you finish. Keep it short: what's done, where things are, what the next person must know.

### Mohamed → Habiba and Nouran
- Date: Thu 10 Dec
- Notes:
  - Step 1 finished 4 days late, so Steps 2 and 4 start late too. Say early if your dates need to move.
  - **Both:** download `cls_resnet50_finetune_best.pt` from the Drive into `outputs/checkpoints/`. `load_encoder_from_checkpoint(path)` (in `src/models/classifier.py`, not `encoders.py`: that would be an import loop) gives back the trained encoder.
  - **Both:** write your task as a class in `src/training/tasks.py` (copy the shape of `ClassificationTask`: `compute_loss` returns `(loss, sums, n)`; set `monitor` and `mode`), then call `train_model(..., task=YourTask())`. Add your `train` function to `TASKS` in `src/cli.py`; don't edit `main()`. MLflow names are `train/<name>` and `val/<name>` for every key in `sums`.
  - **Habiba:** `ColorizationDataset` and `get_color_transforms` are in `src/data/color.py`; `lab_to_rgb(L, ab)` turns a prediction back into an image. Starter config: `configs/color_resnet50_unet.yaml`.
  - **Nouran:** `Vocabulary`, `CaptionDataset` and `collate_captions` (use it as the DataLoader's `collate_fn`) are in `src/data/captions.py`; `configs/vocab.json` has 1,191 words, `<pad>` is 0. `max_len` 25 is in `base.yaml`. Starter config: `configs/cap_lstm_attention.yaml`.
  - Run `python -m pytest` before your PR: 35 tests, all must pass. Details and vocabulary numbers are in `docs/report_notes.md` (Milestone 2, Step 1).

### Habiba → Jana
- Date: Sun 13 Dec
- Notes:
  - Step 2 finished 3 days late (it started late after Step 1), so Step 3 starts late too.
  - **Checkpoints** (put them in `outputs/checkpoints/`): [`color_resnet50_unet_best.pt`](https://drive.google.com/file/d/1zUel7qEtuaiP1T7yN8uCZOfK8GFJbdjW/view?usp=drive_link) and [`color_scratch_unet_best.pt`](https://drive.google.com/file/d/1dHq0F8usTXhEXbRVWZlNCXggSmD58Iso/view?usp=drive_link). MLflow runs `color_resnet50_unet` (1db8e06c) and `color_scratch_unet` (839e701c) in `plumage-milestone2`; `mlflow.db` is in `milestone2_colorization/` on my Drive.
  - Results: test L1 0.0650 (ResNet-50 U-Net) vs 0.0724 (scratch). Both best at epoch 20 (still improving). Colors are muted (browns and greens come out greyish), so the colorfulness score will matter.
  - `load_colorizer(path, device)` in `src/models/colorizer.py` returns `(model, cfg)` from the colorization checkpoint alone. The model takes `L` `[B, 1, H, W]` in [0, 1] (any size) and returns ab in [-1, 1]; `lab_to_rgb(L, ab)` turns that into an image.
  - Add PSNR in `ColorizationTask.extra_val_metrics`. `save_color_grid` in `src/visualization/color_plots.py` draws `gray | ours | ground truth`.
  - ImageNet vs CUB experiment: copy `color_resnet50_unet.yaml` and set `model.encoder_checkpoint: null` (plain ImageNet ResNet-50); everything else stays the same. `notebooks/02_colorization_train_colab.ipynb` trains on Colab (~24 min on a T4).

### Nouran → Abdallah
- Date: Sun 13 Dec
- Notes:
  - Checkpoints (on the Drive): `cap_lstm_attention_best.pt`, `cap_transformer_best.pt`. MLflow runs: `cap_lstm_attention`, `cap_transformer` (experiment `plumage-milestone2`). Each checkpoint holds only the decoder and its config; the encoder is loaded from `model.encoder_checkpoint`.
  - **Features:** `outputs/features/<encoder checkpoint name>_<train|val|test>.pt` = `{"features": float16 [N, 49, C], "captions": N lists of cleaned captions}`. `python -m src.cli train --task captioning ...` creates them if missing. For the scratch-CNN experiment, set `model.encoder: scratch_cnn` and `model.encoder_checkpoint` to the scratch checkpoint in a new config; features are saved under a different name, so nothing is overwritten.
  - **Load features for metrics:** `CachedCaptionDataset(load_features(cfg, "test"), vocab, "eval", max_len)` gives `(features [49, C], all reference captions)`; use `collate_captions`. Test features are already cached.
  - **Decoders:** `build_captioner(cfg)` in `src/models/captioner.py`. Both have `forward(features, captions_in) -> logits` and `generate(features, max_len) -> (ids, attention)`; the LSTM returns attention `[B, L, 49]`, the Transformer returns `None`. `generate(..., method="beam", beam_size=k)` raises `NotImplementedError`: that is yours to add. Call `model.eval()` before `generate`. Decode ids with `vocab.decode(ids)`. `forward(..., return_attention=True)` (LSTM only) also gives the attention during teacher forcing.
  - **Task:** `CaptioningTask` in `src/training/tasks.py`. Its val loss is the plain cross-entropy per word over all 10 captions of every val image (perplexity = exp(loss)). Add val BLEU-4 in `extra_val_metrics` (it already writes 5 sample captions per epoch to MLflow there). I added a `before_step` hook to `Task` and `run_epoch` for gradient clipping.
  - Add `predict` for `captioning` to `TASKS` in `src/cli.py`.

### Jana → Mohamed
- Date: Mon 14 Dec
- Notes:
  - **Final colorization model:** `color_resnet50_imagenet_bins_best.pt` (on the Drive): Habiba's ResNet-50 U-Net trained with Zhang et al.'s color-bin loss instead of L1, chosen for its colors. Test: PSNR 22.66 dB, SSIM 0.919, MAE 13.46, colorfulness 38.9 (real photos 38.5). Why it was chosen over the L1 models is in the report notes (Step 3, final model).
  - **Most accurate by pixels:** `color_resnet50_unet_best.pt` (L1, CUB encoder; Drive link in Habiba → Jana): 24.40 dB, but dull colors (colorfulness 24.5).
  - **Experiment checkpoint** (not needed for the demo): `color_resnet50_imagenet_unet_best.pt` on the Drive. Same scores within noise, so Milestone 1 training neither helps nor hurts colorization.
  - **Predict:** `python -m src.cli predict --task colorization --image bird.jpg --checkpoint outputs/checkpoints/color_resnet50_imagenet_bins_best.pt` saves `<image>_<checkpoint>.png` (`gray | colorized | original`; no original panel for a black-and-white photo) and `<image>_<checkpoint>_colorized.png` to `outputs/predictions/`. It needs only that checkpoint. For `demo`, the core is in `predict_colorization` in `src/cli.py`: `load_colorizer` → resize (no crop) → `rgb_to_lab` → L/100 → model → `to_rgb(L, ab)`.
  - **Other commands:** `analyze --task colorization --checkpoint <ckpt>` (test metrics and figures in `outputs/analysis/<checkpoint>/`, about 3 min on a GPU, 30 min on a CPU) and `benchmark --task colorization` (gray baseline and Zhang et al.; needs `git clone https://github.com/richzhang/colorization external/colorization`, which is in `.gitignore`).
  - **Benchmark:** PSNR: our L1 model 24.40 dB, Zhang et al. SIGGRAPH17 23.62, our final bins model 22.66, gray baseline 22.60, ECCV16 21.85. Colorfulness: ECCV16 39.6, our bins model 38.9, SIGGRAPH17 29.4, our L1 model 24.5 (real photos 38.5). Full table and reasons in `docs/benchmark.md`.
  - **For the report:** results, experiment, best/worst and per-species findings, benchmark summary and final model are in `docs/report_notes.md` (Milestone 2, Step 3). Figures: `docs/figures/color_*.png`. The MLflow runs (`color_resnet50_imagenet_unet`, `analyze_*`, `benchmark_colorization`) are in `mlflow.db`.
  - `notebooks/04_colorization_eval_kaggle.ipynb` reruns everything on Kaggle (GPU T4, Internet on, a dataset with the two checkpoints) in about 50 min.

### Abdallah → Mohamed
- Date: Tue 15 Dec
- Notes:
  - **Final captioning model:** `cap_lstm_attention_best.pt` (Nouran's LSTM with attention, on the Drive) with **beam 3**. Test, all 10 references: BLEU-4 0.677, METEOR 0.402, ROUGE-L 0.754, CIDEr 0.801. Why it was chosen is in the report notes (Step 5, final model).
  - **Predict needs two checkpoints:** `python -m src.cli predict --task caption --image bird.jpg --checkpoint outputs/checkpoints/cap_lstm_attention_best.pt --beam 3 --attention` loads the decoder **and** the Milestone 1 encoder, `outputs/checkpoints/cls_resnet50_finetune_best.pt`, plus `configs/vocab.json`. It prints the caption and saves the attention maps to `outputs/predictions/<image>_<checkpoint>_attention.png`. No dataset needed.
  - **For `demo`**, the core is in `predict_captioning` in `src/cli.py`: `load_captioner` → `load_frozen_encoder` → `encode_regions` → `generate_captions(..., "beam", 3)`. The encoder is the final classifier's checkpoint, so `demo` needs 3 files in total: classifier, colorizer, caption decoder.
  - **Say this in the report and the video:** the beam 3 captions are mostly one template with the right colors ("this bird has wings that are … and has a … belly"); 99.6% of them exist word for word in train. `--beam 1` (greedy) gives more varied captions with lower scores. The report notes explain why, with numbers.
  - **Experiment:** the same decoder on scratch-CNN features gets CIDEr 0.729 instead of 0.801. Its checkpoint, `cap_lstm_attention_scratch_best.pt`, is not needed for the demo.
  - **Benchmark:** BLIP-base zero-shot gets CIDEr 0.037, mostly because it doesn't write in the CUB style. Published CUB scores are in `docs/benchmark.md`.
  - **Other commands:** `analyze --task caption --checkpoint <ckpt>` and `benchmark --task caption`. METEOR needs Java; without it that one metric is skipped.
  - Figures: `docs/figures/cap_*.png`. MLflow runs (`cap_lstm_attention_scratch`, `analyze_cap_*`, `benchmark_captioning`) are in `mlflow.db`. `notebooks/06_captioning_eval_kaggle.ipynb` reruns everything on Kaggle in about 45 min.

### Mohamed → Team (submission)
- Date:
- Notes:
