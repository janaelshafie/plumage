# Milestone 1 — Report notes

## Step 1 — Project setup and data pipeline (Jana)

**What I did**
- Made the folder structure from section 5.2 of the brief, `requirements.txt` and the README.
- Config files in YAML. `configs/base.yaml` has the shared settings, and other configs (like `cls_scratch.yaml`) start from it and only change what they need.
- `CUBDataset` loads the Hugging Face splits `Multimodal-Fatima/CUB_train` (5,994 images) and `CUB_test` (5,794 images). Every image is converted to RGB because a few CUB images are grayscale.
- A validation split: 10% of each class from the train set (seed 42), saved in `configs/splits/val_indices.json`.
- `build_dataloaders(cfg)` gives the train, val and test loaders.
- MLflow tracking in `src/utils/tracking.py`, and the CLI (`python -m src.cli eda/train/tune/predict`).

**Why**
- The dataset only has train and test. If we tuned on test, our test accuracy would look better than it really is, so we take val from train and use test only once at the end.
- Each class has only ~30 images. A normal random split could give some classes 0 or 1 val images, so we split per class to get exactly 3 per class.
- We saved the val indices in a file so everyone tunes on the same 600 images.
- All the MLflow code is in one file, so the training code doesn't depend on MLflow directly.

**Problems**
- `data/` in `.gitignore` also ignored `src/data/` by mistake. Changed it to `/data/`.

## Step 2 — EDA, cleaning, preprocessing and augmentation (Habiba)

All numbers come from `python -m src.cli eda --config configs/base.yaml`. It saves the figures, CSVs and `summary.json` to `outputs/figures/eda/`.

| What we found | What we did | Why |
|---------------|-------------|-----|
| **Classes:** train has 26–27 images per class (imbalance 1.04), val has exactly 3, test has 11–30 (imbalance 2.73; smallest: Least Auklet, Crested Auklet, Spotted Catbird). | No class weights. We report macro F1 next to accuracy. | Train is balanced, so class weights wouldn't change anything. Test is not balanced, and macro F1 counts every species equally. |
| **Image sizes:** almost all images have a longest side of 500 px (median 500×375). Aspect ratio goes from 0.38 to 3.6 (median 1.33). 148 images have a side smaller than 224 px. | Train: `RandomResizedCrop(224, scale=(0.5, 1.0))`. Val/test: `Resize(256)` + `CenterCrop(224)`. | Images are bigger than 224, so we don't lose much detail. We kept at least 50% of the image in the crop because the bird is often small. |
| **Color modes:** 11,780 RGB and 8 grayscale images (4 train, 4 test). No file is broken. | Keep them and convert to RGB. | Only 8 images, and they still show the right bird. |
| **Duplicates:** pHash (≤ 4 bits different) found 8 candidate pairs, but 3 were just different birds on a plain sky or snow background. We checked again with dHash (≤ 8): real duplicates differ by 0–1 bits, wrong matches by 15–17. In the end: 3 train–train pairs and 2 train–test pairs (Bronzed Cowbird, Prothonotary Warbler). | Removed 5 train images (`data.exclude_train_files`), so train went from 5,394 to 5,389. | The train–test duplicates mean the model would see test images while training, which makes test accuracy too high. Val and test are not changed. |
| **Color mean/std** of our train images: mean (0.486, 0.501, 0.433), std (0.232, 0.228, 0.267). ImageNet: mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225). | Pretrained models use ImageNet values, and the scratch model uses `normalization: cub`. | Pretrained models expect the values they were trained with. Our images are greener and bluer than ImageNet (trees, sky, water). |
| **Captions:** every image has exactly 10 captions. Captions are 15.3 words on average (median 14, 95% under 24, longest 66). | For Milestone 2, captions can be cut at about 25–30 words. | That covers more than 95% of the captions. |
| **Caption noise:** about 100 captions have a broken character (` `) instead of every space (`this  bird  has…`). Other odd characters: `/` 266 times, `;` 247, `&` 196, plus quotes and brackets. | `clean_caption` replaces ` ` with a space, `&` with "and" and `/` with a space, lowercases everything, removes other symbols and fixes spaces around punctuation. | Without this, those captions would become one giant "word" each. |
| **Vocabulary:** 6,690 different words before cleaning and 4,076 after. Only 1,243 words appear 5 times or more; the other 2,833 are rare and are mostly typos (`abdomin`, `abdomon`, `aare`, `ablack`). | Rare words are saved in `rare_words.csv`. For Milestone 2 we'll keep words that appear at least 5 times and replace the rest with `<unk>`. | This removes almost all typos without fixing 2,800 words by hand. |

**Augmentation** (`src/data/transforms.py`): random crop, horizontal flip, rotation up to 10°, and small changes in brightness, contrast and saturation (0.2) and hue (0.02). No vertical flips, because birds are never upside down. We kept the hue change very small because color is what separates many species (for example Summer Tanager vs Scarlet Tanager). `augmentation_preview.png` shows 8 examples.

**Problems**
- pHash alone matched different birds on plain backgrounds. Lowering the threshold would have missed the Laysan Albatross duplicate (pHash distance 4, dHash 0), so we added dHash as a second check.
- The EDA takes about 3 minutes because it opens all 11,788 images.

## Step 3 — CNN from scratch, training and metrics (Nouran)

**What I did**
- `ScratchCNN` in `src/models/encoders.py`: 5 blocks of (Conv-BN-ReLU ×2, then MaxPool), channels 32 → 64 → 128 → 256 → 512, then global average pooling. `forward_features()` gives the 7×7×512 feature map, and `get_gradcam_layer()` gives the last conv layer for Grad-CAM in Step 5.
- `Classifier` in `src/models/classifier.py`: dropout + one linear layer. `build_model(cfg)` picks the encoder from the config, so changing to ResNet-50 later is a one-line config change.
- `train_model()` in `src/training/trainer.py`: AdamW, cosine learning-rate schedule, mixed precision (only on GPU), early stopping on val accuracy, saves the best model, and logs every epoch to MLflow. The same function will train the pretrained models and the tuning trials.
- `evaluate()` in `src/evaluation/metrics.py`: accuracy, top-5 accuracy, macro precision, recall and F1, and the confusion matrix.
- `plot_training_curves()` in `src/visualization/curves.py`: train vs val loss and accuracy.
- `python -m src.cli train --task classification --config configs/cls_scratch.yaml` runs everything: training, curves, test evaluation and MLflow logging.
- Total: 4.82M parameters (4.72M in the encoder, 103k in the classifier).

| Block | Channels | Output size (224px input) |
|---|---|---|
| 1 | 3 → 32 | 112×112 |
| 2 | 32 → 64 | 56×56 |
| 3 | 64 → 128 | 28×28 |
| 4 | 128 → 256 | 14×14 |
| 5 | 256 → 512 | 7×7 |
| Pooling + linear | 512 → 200 | 1×1 |

**Settings** (`configs/cls_scratch.yaml`): CUB normalization, dropout 0.3, AdamW with lr 3e-4 and weight decay 1e-4, cosine schedule, up to 40 epochs, early stopping after 10 epochs without improvement, mixed precision on.

**Why**
- *Global average pooling instead of flatten:* the last layer is 512 → 200 instead of 25,088 → 200, so there are far fewer parameters and less overfitting.
- *`forward_features` and `get_gradcam_layer` on the encoder:* Grad-CAM (Step 5) and colorization (Milestone 2) both need the feature map before pooling.
- *AdamW + cosine schedule:* it trains well without much learning-rate tuning.
- *Early stopping on val accuracy, not val loss:* accuracy is what we report, and with only ~27 images per class the val loss can keep going down while accuracy stops improving.
- *Mixed precision only on GPU:* the same code runs on a laptop CPU and on the T4.

**Baseline run**
- One epoch at 224px takes about 16 minutes on my CPU, so 30–50 epochs would take 8–13 hours. So we did the full run on a Kaggle T4 GPU.
- To check that everything works, I did a short run with 96px images and 3 epochs (temporary config, not committed): train loss went from 5.24 to 4.54, val accuracy from 2.2% to 4.5%, and test accuracy was 4.9% (macro F1 2.9%). The numbers are low because it was only 3 epochs on small images. This run was only to test the code.
- **Full run (40 epochs, 224px, Kaggle T4):**

| Metric | Result |
|---|---|
| Best val accuracy | 38.3% (epoch 39) |
| Test accuracy | 40.2% |
| Top-5 test accuracy | 72% |
| Macro F1 (test) | 38.8% |
| Final train accuracy | 47.3% |

![Training curves](figures/scratch_baseline_curves.png)

- Random guessing would give 0.5%, so 40% is much better than chance, but it is still modest. We only have about 27 training images per species, the species look very alike, and the model starts with no pretrained knowledge.
- Early stopping didn't trigger, because val accuracy was still improving near the end. The model might gain a little more with more epochs, but the learning rate was almost 0 by then.
- Train accuracy (47.3%) is about 9 points above val (38.3%), so there is some overfitting, but not much. Dropout and augmentation helped here.
- Test accuracy came out a bit higher than val. Val has only 600 images, so its number moves around by a few points. We didn't use test for any decision.
- Macro F1 is close to accuracy, so the model isn't only doing well on the species with more test images.

**Problems**
- The first `train` run crashed when starting MLflow. On Windows, MLflow's default database path breaks when the user folder name has a space (`C:/Users/Nouran Mokhtar/...`). We fixed it by setting the path ourselves with `mlflow.set_tracking_uri("sqlite:///mlflow.db")` in `start_run()`.

## Step 4 — Transfer learning and hyperparameter tuning (Mohamed)

**What I did**
- `ResNet50Encoder` in `src/models/encoders.py`: ResNet-50 with ImageNet weights (`IMAGENET1K_V2`). I kept every layer up to `layer4` and removed its average pooling and 1000-class layer. It has the same methods as `ScratchCNN`, so the trainer, metrics and CLI didn't change. It gives a 2048×7×7 feature map and a 2048 vector.
- `model.freeze_backbone` in the config. When it is `true`, the encoder weights are locked and only the last layer learns. The encoder is also kept in eval mode, because BatchNorm keeps updating its running mean/std in train mode even when the weights are locked.
- Two configs: `cls_resnet50_frozen.yaml` (lr 1e-3, 15 epochs) and `cls_resnet50_finetune.yaml` (lr 1e-4, 20 epochs). Both use ImageNet normalization and early stopping after 5 epochs.
- `grid_search` and `random_search` in `src/training/tuning.py`, and the `tune` CLI command. Each trial is 5 epochs, starts from the same seed and is its own MLflow run. Grid tries lr {1e-4, 3e-4} × weight decay {1e-4, 1e-3}. Random tries 4 log-uniform values between the same limits.
- Runs are now named after their config file, so two ResNet-50 runs don't overwrite each other's checkpoint.
- One new test: freezing locks the encoder and keeps the last layer trainable.

**Why**
- *Pretrained model:* we only have ~27 images per species. ResNet-50 already learned edges, textures and shapes from 1.2M ImageNet images.
- *Frozen vs fine-tuned:* frozen only trains the last layer (fast, keeps ImageNet features as they are). Fine-tuned lets every layer adapt to birds, with a small lr so the ImageNet knowledge isn't destroyed.
- *ImageNet normalization:* ResNet-50 was trained with these values.
- *Random search between the grid values:* if it picked from the same 4 points it would just be the grid in another order.

**Results (Kaggle T4)**

| Model | Trainable params | Epochs | Train acc | Best val acc | Test acc | Macro F1 | Time |
|---|---|---|---|---|---|---|---|
| Scratch CNN (Step 3) | 4.82M | 40 | 47.3% | 38.3% | 40.2% | 38.8% | — |
| ResNet-50 frozen | 0.41M (of 23.9M) | 15 | 81.9% | 61.0% (epoch 11) | 64.3% | 64.0% | 9.6 min |
| **ResNet-50 fine-tuned** | 23.9M | 20 | 99.1% | **82.0%** (epoch 16) | **82.9%** | **82.9%** | 13.3 min |
| ResNet-50 tuned (lr 1.35e-4, wd 1.67e-4) | 23.9M | 16 (early stop) | 99.4% | 81.3% (epoch 11) | 81.8% | 81.8% | 10.7 min |

![Frozen ResNet-50](figures/cls_resnet50_frozen.png)
![Fine-tuned ResNet-50](figures/cls_resnet50_finetune.png)

- Frozen is 24 points above scratch while training only the last layer. Val stopped improving after epoch 11, so one linear layer on fixed features reaches its limit.
- Fine-tuned is 18.6 points above frozen and more than double the scratch CNN. Train accuracy reaches 99% while val stays around 82%, so it memorizes the training images, but val loss doesn't rise, so val accuracy isn't hurt.

**Hyperparameter tuning: it did not improve the accuracy**

| Search | Best lr | Best weight decay | Best val acc (5 epochs) | Trials | Time |
|---|---|---|---|---|---|
| Grid | 3e-4 | 1e-4 | 79.5% | 4 | 12.5 min |
| Random | 1.35e-4 | 1.67e-4 | 79.7% | 4 | 12.6 min |

We trained the best setting (random search, 79.7%) for the full 20 epochs. It got 81.3% val and 81.8% test, a bit **below** the untuned fine-tuned model (82.0% val, 82.9% test). Why:
- **The trials were only 5 epochs.** The best setting over 5 epochs isn't always the best over 20, and their scores are lower than a full run (79.5% vs 82.0%) because the model hasn't finished learning.
- **The differences were noise.** All 6 trials with lr between 1.35e-4 and 3e-4 landed between 78.2% and 79.7%. On 600 val images, 1 point is about 6 images, so the "winner" wasn't really better.
- **The default was already good.** Every lr in the range gives about 80%, so lr 1e-4 was already a good choice.

**Final model:** we choose by **val**, not test. The untuned fine-tuned ResNet-50 (`configs/cls_resnet50_finetune.yaml`) has the best val accuracy (82.0%), so it is our final model: **82.9% test accuracy, 82.9% macro F1**. Checkpoint: `cls_resnet50_finetune_best.pt` on the team Drive.

**Problems**
- Both ResNet-50 runs were named `resnet50-baseline`, so the second run would have overwritten the first one's checkpoint and curves. Runs are now named after their config file.

## Step 5 — Grad-CAM, inference, error analysis and benchmarking (Abdallah)

**What I did**
- Our own Grad-CAM in `src/visualization/gradcam.py`, with no extra library. A forward hook on `model.get_gradcam_layer()` saves the feature maps, and a hook on that output tensor saves their gradients during backward. Each channel's gradient is averaged into one weight; we take the weighted sum of the maps, apply ReLU, resize to 224×224 and scale to 0..1. This is the last conv layer (512×7×7) for the scratch CNN and `layer4` (2048×7×7) for ResNet-50.
- `load_checkpoint()` in `src/models/classifier.py` rebuilds a model from its checkpoint, because the checkpoint holds its own config. `ResNet50Encoder(pretrained=False)` skips the ImageNet download in that case, since our weights replace it anyway.
- `predict` command: prints the top-5 species for one image and, with `--gradcam`, saves the heatmap. It reads the species names from `configs/class_names.json`, so it doesn't need the 1.2 GB dataset.
- `analyze` command: evaluates a checkpoint on the test set and finds the 5 most confused species pairs (`most_confused_pairs()` in `metrics.py`). It saves Grad-CAM grids of 6 correct and 6 wrong predictions (random, seed 42), and with `--compare` shows a second model on the same images. Everything is logged to MLflow as `analyze_<model>`.
- `docs/benchmark.md` compares us with published ResNet-50 results, and `docs/references.md` lists every source.
- 3 new tests: Grad-CAM shape and range (also with a frozen encoder), `load_checkpoint`, and `most_confused_pairs`.

**Why**
- *Grad-CAM on the last conv layer:* it is the last layer that still knows *where* things are (7×7), and its channels are the most "species-like" features. Earlier layers detect edges and textures.
- *ReLU:* we only want the regions that make the class score go up, not the ones that argue against it.
- *`requires_grad` on the input image:* in the frozen ResNet-50 no encoder weight needs a gradient, so PyTorch wouldn't record the graph through `layer4` and the gradient hook would never run. Making the input need a gradient fixes it without changing the result.
- *Each model gets its own preprocessing:* the scratch CNN was trained with CUB mean/std and ResNet-50 with ImageNet mean/std, so `predict` and `analyze` take the normalization from the checkpoint's config.
- *Confused pairs counted in both directions:* "A predicted as B" and "B predicted as A" are the same problem: the model can't tell A and B apart.

**Check:** `analyze` reproduces the test numbers from Steps 3 and 4 exactly: scratch 40.2% accuracy / 38.8% macro F1, ResNet-50 82.9% / 82.9%.

**Most confused species pairs (test set, mistakes in both directions)**

| # | Scratch CNN | ResNet-50 fine-tuned |
|---|---|---|
| 1 | Eared Grebe ↔ Horned Grebe: 13 | Long-tailed Jaeger ↔ Pomarine Jaeger: 15 |
| 2 | Arctic Tern ↔ Common Tern: 13 | Chuck-will's-widow ↔ Whip-poor-will: 14 (all 14 one way) |
| 3 | Loggerhead Shrike ↔ Great Grey Shrike: 12 | Brandt's Cormorant ↔ Pelagic Cormorant: 14 |
| 4 | Arctic Tern ↔ Forster's Tern: 12 | Acadian Flycatcher ↔ Yellow-bellied Flycatcher: 12 |
| 5 | Blue-winged Warbler ↔ Prothonotary Warbler: 12 | Arctic Tern ↔ Common Tern: 12 |

- Every ResNet-50 pair is two species of the **same family** that look almost the same, and even birders separate them by small details or by their song. These are "honest" mistakes.
- The scratch CNN also mixes up birds that only share a color: Blue-winged and Prothonotary Warblers are both yellow but otherwise look different. It relies on color more than on shape.
- Chuck-will's-widow → Whip-poor-will goes only one way (14 + 0): ResNet-50 calls both of them Whip-poor-will.

**Grad-CAM findings**

![ResNet-50 correct](figures/gradcam_resnet50_correct.png)
![ResNet-50 wrong](figures/gradcam_resnet50_wrong.png)
![Scratch CNN wrong](figures/gradcam_scratch_wrong.png)
![Scratch vs ResNet-50](figures/gradcam_scratch_vs_resnet50.png)

- **ResNet-50, correct (92–100% confidence):** the heat is on the bird's body, breast and wing pattern, for example the stripes of the Black-and-white Warbler or the streaks of the Palm Warbler. The background stays cold.
- **ResNet-50, wrong (41–75% confidence):** the confidence is clearly lower, so the model "knows" it is unsure. Most mistakes are lookalikes (Common Tern → Forster's Tern, Cliff Swallow → Barn Swallow, Carolina Wren → Marsh Wren on a blurry photo). In a few the attention is off the bird: on the Ovenbird it looks at the legs and perch, and on the Cliff Swallow at the reeds. One mistake is about shape: a Bank Swallow photographed from below in flight is called a Pomarine Jaeger (75%), with the heat on the wing silhouette, the only thing visible against the sky.
- **Scratch CNN, wrong (4–37% confidence):** it often looks at the **background**. On the Elegant Tern the heat covers the water and the small bird in the corner gets almost none (prediction: Horned Grebe, also a water bird). On the House Wren the heat is on the sky above the bird. It learned shortcuts like "water means a water bird", which is expected with ~27 images per class and no pretraining. Some of its mistakes still make sense: Brown Thrasher → Northern Flicker, both with a spotted breast.
- **Side by side:** on the Brown Thrasher and the Sayornis the scratch CNN is wrong, while ResNet-50 is right at about 95% and focuses on the spotted breast and the body. There are also counterexamples. The scratch CNN gets a Canada Warbler right (24%) that ResNet-50 calls a Yellow-throated Vireo (53%). On the Red-breasted Merganser ResNet-50 is right but its heat is scattered over the water. Grad-CAM shows where the evidence is, not a guarantee that the model is right for the right reason.

**Benchmark** (details in `docs/benchmark.md`): at the same 224 px input, our fine-tuned ResNet-50 (82.9%) matches the published ResNet-50 result of 81.5% (Li et al., DT-RAM). Papers at 448 px report 84.5–85.3%, and DT-RAM measured that going from 224 to 448 alone adds 3 points. We also use stronger ImageNet weights (`IMAGENET1K_V2`), train on 10% fewer images (val held out) and for 20 epochs instead of 90.

**Problems**
- Building ResNet-50 to load our checkpoint downloaded the ImageNet weights first (~100 MB) and then threw them away, and `predict` failed without internet. Fixed with `pretrained=False` when loading a checkpoint.
- The species list in the dataset is **not in alphabetical order** (label 199 is Common Yellowthroat), so `class_names.json` is saved in label order and must never be sorted.
- Grad-CAM maps are only 7×7 before resizing, so they show regions, not fine details like an eye ring.

---

## Milestone 2

### Step 1 — Foundation: data, vocabulary, task-agnostic trainer, CLI registry (Mohamed)

**What I did**
- `src/data/color.py`: `rgb_to_lab` / `lab_to_rgb` (with `scikit-image`) and `ColorizationDataset`, which gives `(L, ab)`: `L` is `[1, 224, 224]` scaled to [0, 1] (L / 100), `ab` is `[2, 224, 224]` scaled to about [-1, 1] (ab / 128). `get_color_transforms` only does geometric changes: random crop and horizontal flip for train, resize 256 + center crop 224 for val/test.
- `src/data/captions.py`: `Vocabulary` (`build`, `encode`, `decode`, `save`, `load`) with the special tokens `<pad>=0, <bos>=1, <eos>=2, <unk>=3`; `CaptionDataset`, which in `train` mode gives the image and one random caption out of the 10 as ids, and in `eval` mode the image and all reference captions as text; `collate_captions`, which pads the captions of a batch to the longest one. Images use the Milestone 1 transforms.
- `configs/vocab.json`: the vocabulary, built with `python -m src.data.captions` from the train captions only and committed. New `captions:` section in `base.yaml` (`vocab_path`, `min_freq: 5`, `max_len: 25`).
- `load_encoder_from_checkpoint(path)` in `src/models/classifier.py`: rebuilds a Milestone 1 classifier from its checkpoint and returns only its encoder. Tested on `cls_resnet50_finetune_best.pt`: it gives a 2048×7×7 feature map (49 regions for captioning).
- Task-agnostic trainer: `train_model(..., task)`. What differs per task is in a `Task` class in `src/training/tasks.py` (Strategy pattern): `compute_loss` (loss and the numbers to log for one batch), `extra_val_metrics` (scores that need the whole val set, e.g. BLEU later), and `monitor` / `mode` (which val number picks the best model, and whether higher or lower is better). The Milestone 1 code became `ClassificationTask`. `train_one_epoch` and `validate` were almost the same code, so they became one `run_epoch`.
- CLI task registry: a `TASKS` dict in `src/cli.py` maps each task to its `train` / `tune` / `predict` / `analyze` functions. `--task caption` is a short name for `captioning`. Colorization and captioning print "not implemented yet" until Steps 2–5 add their functions.
- MLflow experiment is now `plumage-milestone2`. Skeleton configs `color_resnet50_unet.yaml` and `cap_lstm_attention.yaml` point to the Milestone 1 checkpoint.
- New libraries: `scikit-image`, `nltk`, `pycocoevalcap`, `transformers`.
- Tests (35 in total, all passing): batch shapes of both datasets, Lab round trip, vocabulary round trip / `<unk>` / cutting / save-load, caption batch padding, loading an encoder from a checkpoint, classification trains for 1 epoch, the CLI alias and the new configs.

**Vocabulary**

| | |
|---|---|
| Train captions | 53,940 (5,394 images × 10) |
| Distinct words | 3,881 |
| Vocabulary (words seen ≥ 5 times + 4 special tokens) | 1,191 |
| `<unk>` rate, train words | 0.50% |
| `<unk>` rate, val words | 0.57% |
| Train captions cut by `max_len` 25 | 4.0% |

**Why**
- *Lab color space:* L is exactly the grayscale image, so the model gets it as input and only predicts the two color channels. In RGB it would have to predict all three channels and redraw the brightness it was already given.
- *Scaling L to [0, 1] and ab to [-1, 1]:* the network trains better on small numbers, and [-1, 1] matches a `tanh` output layer.
- *No color jitter for colorization:* jitter changes the colors, which are the target.
- *`min_freq` 5:* the EDA showed that rare words are mostly typos. Dropping them shrinks the vocabulary from 3,881 to 1,191 words (a smaller output layer that is easier to train), and only about 1 word in 200 becomes `<unk>`, on val as well as on train.
- *Vocabulary from train only:* building it from val or test captions would leak their words into training.
- *`max_len` 25:* the EDA found 95% of captions have 24 words or fewer; only 4.0% of train captions are cut.
- *One random caption per image per epoch:* every epoch sees different sentences for the same image, which works like extra data. Eval keeps all 10 references, because BLEU and CIDEr compare against all of them.
- *Task-agnostic trainer:* without it, colorization and captioning would each copy the training loop and change a few lines, and every fix would have to be made three times. With `task=None` meaning classification, `cli.py` and `tuning.py` did not need changes.
- *Task registry:* Steps 2–5 add their functions to `TASKS` and never edit `main()`, so the two tracks don't get merge conflicts in the same lines.

**Checks**
- Classification gives the same results as before the trainer change: 3 epochs of a small scratch model with the old and the new trainer (same seed) gave an identical history and identical weights. The checkpoint now also stores `val_loss` next to `val_acc`.
- `predict --task classification` with `cls_resnet50_finetune_best.pt` still works (a Black-footed Albatross train image: Black footed Albatross, 99.8%).

**Problems**
- `tests/test_data_step2.py` failed on `main`: a "simplify" commit renamed `get_norm_stats` to `get_mean_std` and removed its error for an unknown normalization name, but the test was not updated. Fixed the name and removed the part that expected the error.
- `load_encoder_from_checkpoint` is in `classifier.py`, not `encoders.py` as planned: it needs `build_model`, and `classifier.py` already imports `encoders.py`, so the opposite import would be a loop.
- The first trainer check wrote test runs into the committed `mlflow.db`. I restored it, and the trainer test now runs in a temporary folder. `mlflow.db` was committed to `main` against the team rule; it should be removed from git and ignored again.
- The vocabulary counts all 5,394 non-val train images, including the 5 duplicates that are removed from training (50 captions out of 53,940, no visible effect).
### Step 2 — Colorization model and training (Habiba)

**What I did**
- `forward_skips(x)` on both encoders (`src/models/encoders.py`): the feature maps at every resolution, for the U-Net's skip connections. `skip_channels` gives their channel counts. The old methods are unchanged.
- `src/models/colorizer.py`: `UNetColorizer(encoder, mean, std, decoder_channels, freeze_encoder)`, `build_colorizer(cfg)` and `load_colorizer(path)` (rebuilds a trained colorizer from its own checkpoint, without the Milestone 1 file; Step 3 needs it for `predict`).
- `ColorizationTask` in `src/training/tasks.py`: L1 loss on ab, best model = lowest val L1. A Task can now have an `on_epoch_end` hook; the colorization task uses it to save a `gray | ours | ground truth` grid of 8 fixed val images after epoch 1 and every 2 epochs (`outputs/figures/colorization/<config>/`, also in MLflow).
- Two-stage training: `train_two_stage` in `src/training/trainer.py`. `train_model` got optional `params`, `epochs`, `first_epoch` and `best` arguments so it can be called once per stage; without them it behaves as before (classification unchanged).
- `python -m src.cli train --task colorization --config configs/color_resnet50_unet.yaml` (or `color_scratch_unet.yaml`): builds the data (`build_color_dataloaders`, same train/val/test images as Milestone 1), trains, saves `outputs/checkpoints/<config>_best.pt`, the curves (with a line where the encoder is unfrozen), the preview grids, and logs parameter counts, training time and test L1 to MLflow.
- `plot_training_curves` now draws one plot per logged number, so it works for colorization (loss only) as well as classification (loss and accuracy, same figure as before).
- Tests: 11 new in `tests/test_colorizer.py` (skip sizes, output shape and range, odd image sizes, frozen encoder gets no gradients, building from a Milestone 1 checkpoint, the L1 loss, a full two-stage run, configs). 46 tests pass.

**Architecture** (224×224 input; decoder levels deepest first)

| Level | Size | ResNet-50 skip (channels) | Scratch CNN skip (channels) | Decoder output channels |
|---|---|---|---|---|
| Input | 224² | L repeated to 3 channels, normalized (ImageNet stats / CUB stats) | | |
| Encoder bottom | 7² | `layer4` (2048) | block 5 (512) | – |
| Decoder 1 | 14² | `layer3` (1024) | block 4 (256) | 256 |
| Decoder 2 | 28² | `layer2` (512) | block 3 (128) | 128 |
| Decoder 3 | 56² | `layer1` (256) | block 2 (64) | 64 |
| Decoder 4 | 112² | stem: conv1-bn-relu (64) | block 1 (32) | 32 |
| Decoder 5 | 224² | the L input (1) | the L input (1) | 16 |
| Head | 224² | 1×1 conv → 2 channels → tanh = ab | | |

Each decoder level: bilinear upsample ×2, concatenate the skip, then two Conv3×3-BN-ReLU.

| Model | Total params | Encoder | Decoder |
|---|---|---|---|
| ResNet-50 U-Net | 32.5M | 23.5M | 9.0M |
| Scratch-CNN U-Net | 7.9M | 4.7M | 3.1M |

**Training settings** (both models, `configs/color_resnet50_unet.yaml` / `color_scratch_unet.yaml`): AdamW, weight decay 1e-4, batch 32, mixed precision, 20 epochs in total. Stage 1: 5 epochs, encoder frozen, decoder lr 3e-4. Stage 2: 15 epochs, everything learns, decoder lr 3e-4, encoder lr 3e-5 (10× lower). Cosine schedule within each stage; early stopping patience 5 within each stage; the checkpoint is the best val L1 over both stages. Augmentation: random crop (50–100%) and horizontal flip only.

**Why**
- *U-Net with skip connections:* the 7×7 bottom map knows *what* is in the image (a bird, water, grass) but not *where* edges are. The skips give the decoder the fine detail from the early layers, so colors stay inside the bird's outline instead of bleeding. The last level gets L itself, the only full-resolution input.
- *L repeated to 3 channels and normalized like the encoder's training data:* the encoders were trained on RGB photos with ImageNet (ResNet-50) or CUB (scratch) statistics. A gray photo as 3 equal channels is what they "expect" from a gray image. `build_colorizer` checks that the config's normalization matches the encoder checkpoint, because a mismatch would not crash, it would just give worse results.
- *tanh output:* ab is scaled to [-1, 1] by the dataset, and tanh can't predict colors outside that range.
- *L1 instead of L2 loss:* colorization is ambiguous (the same gray feather can be brown, red or blue). When the model is unsure, the L2 loss is lowest for the **mean** of the possible colors, which is a dull grey-brown: this is why L2 colorizers look sepia (Zhang et al., 2016, section 3). L1 is lowest for the **median**, which is less washed out, and it punishes big errors less, so the model is not pushed as hard to "safe" grey. It does not fully solve the problem (Zhang et al. use classification over color bins with class rebalancing for that), but it is a simple loss that is easy to compare across models.
- *Two-stage training:* the decoder starts random, so its first gradients are large and noisy. With the encoder frozen first, those gradients can't damage what the encoder learned in Milestone 1. After 5 epochs the decoder is reasonable, and the encoder can adapt to colorization with a 10× lower lr (it only needs small changes).
- *Same decoder and training for both encoders:* so the ResNet-50 vs scratch comparison measures the encoder, not the decoder size or the training recipe.

**Results** (Colab T4, 20 epochs each, `notebooks/02_colorization_train_colab.ipynb`)

| Model | Params | Best epoch | Val L1 | Test L1 | Training time (T4) | MLflow run |
|---|---|---|---|---|---|---|
| ResNet-50 U-Net | 32.5M | 20 | 0.0625 | 0.0650 | 24 min | `color_resnet50_unet` (1db8e06c) |
| Scratch-CNN U-Net | 7.9M | 20 | 0.0696 | 0.0724 | 23 min | `color_scratch_unet` (839e701c) |

L1 is on ab scaled to [-1, 1], so a test L1 of 0.065 is an average error of about 8 ab units (out of roughly -128..127) per pixel and channel. The ResNet-50 encoder is better on val and test (about 10% lower L1): the encoder that is better at recognizing species is also better at guessing colors. The two take almost the same time. We think the data loading (RGB → Lab on the CPU) is the slow part and not the network, but we did not measure it.

Checkpoints: [ResNet-50 U-Net](https://drive.google.com/file/d/1zUel7qEtuaiP1T7yN8uCZOfK8GFJbdjW/view?usp=drive_link), [scratch-CNN U-Net](https://drive.google.com/file/d/1dHq0F8usTXhEXbRVWZlNCXggSmD58Iso/view?usp=drive_link).

**What the val predictions look like** (epoch 20; the last grid shown by the notebook, which is most likely the scratch-CNN U-Net and not the ResNet-50 one. The measured comparison of both models is in Step 3.)
- Works: water and sky become blue, the white albatrosses stay white with a slightly warm tone, dark birds stay dark, colors stay inside the bird's outline (the skip connections do their job).
- Doesn't work: colors are **muted**. Brown albatrosses come out almost grey with a slight brown tint; green grass comes out brown; the pink-orange bill of a Laysan Albatross stays grey. In one image the model paints a blue sky that is grey in the real photo. This is the "safe colors" problem from Zhang et al.: L1 is less greyish than L2, but when a region could be several colors the model still picks something in between. Step 3's colorfulness score will measure how much less colorful our outputs are than the real photos.

Curves: `outputs/figures/curves/<config>.png`. Preview grids: `outputs/figures/colorization/<config>/`.

**Checks**
- A 3-epoch run of the real `train --task colorization` command on 64 train / 16 val / 16 test CUB images (scratch encoder, on a laptop GPU) went through both stages, saved the checkpoint, the curves and the preview grids, and logged to MLflow. The colors there are only a blue tint, as expected after so little training.
- `python -m pytest`: 46 passed (35 old + 11 new), so Milestone 1 still works.

**Problems**
- The trainer had a single optimizer over all parameters and one learning rate, so two-stage training with a different encoder lr was not possible. Instead of copying the loop, I added optional arguments to `train_model` and call it once per stage.
- Stage 1 prints `epoch 1/5` and stage 2 continues at `epoch 6/20`, because each stage is one `train_model` call; the epoch numbers in MLflow and the checkpoint are global.
- `lab2rgb` warns when a predicted Lab color can't be shown on screen and clips it. That is normal for model outputs, so the preview grid hides that warning.
- Both models had their best val L1 at the **last** epoch (20), so they were still improving and 20 epochs was not enough to converge. We kept 20 to stay inside the time plan; training longer (or a lr schedule with a longer stage 2) is the first thing to try.
- The colors are muted (see above): the main weakness of a regression loss for colorization.
- In the first preview grids the epoch title was drawn over the column names; fixed after training.

### Step 3 — Colorization evaluation, experiment, benchmark and predict (Jana)

**What I did**
- `src/evaluation/color_metrics.py`: PSNR, SSIM, MAE and colorfulness, and `evaluate_colorizer(colorize, loader, device)`, which measures **any** function that turns L into ab: our models, the grayscale baseline (`gray_colorize`, ab = 0 everywhere) and the Zhang et al. models all go through the same code. 5 tests in `tests/test_color_metrics.py`.
- Val PSNR during training: `ColorizationTask.extra_val_metrics` logs `val/psnr` to MLflow every epoch. The best epoch is still chosen by val L1, the loss the model is trained on.
- `analyze --task colorization --checkpoint <ckpt>`: test-set metrics (`metrics.json`), one row per test image (`per_image.csv`) and figures: 8 test birds spread over the species, the 5 best and 5 worst images by PSNR, and the mean PSNR of the 10 hardest and 10 easiest species. Everything is logged to MLflow as `analyze_<model>`.
- `predict --task colorization --image <photo> --checkpoint <ckpt>`: converts the photo to gray (its L channel), colorizes it and saves `gray | colorized | original`, plus the colorized image alone. A photo that is already black and white gets `gray | colorized`. It needs only the colorization checkpoint.
- `benchmark --task colorization`: the grayscale baseline and Zhang et al. ECCV16 and SIGGRAPH17 on our test set (`src/models/external_colorizers.py`).
- Experiment config `configs/color_resnet50_imagenet_unet.yaml`: the ResNet-50 U-Net with the plain ImageNet encoder instead of our CUB fine-tuned one.
- Second experiment, colorization as classification over color bins (Zhang et al., 2016) to fix the dull colors: `src/data/color_bins.py` (bins measured on the train split, saved in `configs/color_bins.json`), `BinUNetColorizer` in `src/models/colorizer.py`, `ColorBinsTask` in `src/training/tasks.py`, `configs/color_resnet50_imagenet_bins.yaml`; 6 tests in `tests/test_color_bins.py`. `analyze --compare <checkpoint>` draws two colorizers side by side.
- `notebooks/04_colorization_eval_kaggle.ipynb` and `notebooks/05_colorization_bins_kaggle.ipynb` run the GPU parts on Kaggle.

**The metrics.** Every metric compares two RGB images built from the **same L** (the gray input): one with the predicted ab, one with the real ab. The brightness is identical, so every difference comes from the colors.

| Metric | What it measures | Better |
|---|---|---|
| PSNR (dB) | Pixel error on a log scale: 10·log10(1 / mean squared error), images in [0, 1]. +3 dB ≈ half the squared error. | Higher |
| SSIM | Local brightness, contrast and structure compared in small windows; closer to what a person notices than pixel error. Up to 1. | Higher |
| MAE | Mean absolute error per pixel and RGB channel, on the 0–255 scale. | Lower |
| Colorfulness | Hasler & Süsstrunk (2003): spread and offset of the red–green and yellow–blue opponent channels. 0 = gray. | Close to the real photos |

- PSNR and SSIM stay high even for the gray baseline, because the lightness, which carries most of the image, is given. So the gap between a model and the **grayscale baseline** is the number to look at, not the PSNR on its own.
- PSNR and MAE reward "safe" colors: when a region could be red or blue, a dull color in between has a lower average error than a confident wrong guess. Colorfulness catches that: a model that plays safe has a much lower colorfulness than the real photos.
- PSNR is capped at 60 dB (an invisible error). Without the cap, the 4 grayscale test photos would give the grayscale baseline an infinite PSNR and an infinite average.

**Results** (test set, 5,794 images, 224×224 center crop)

| Model | Params | Val L1 | Test PSNR (dB) | SSIM | MAE | Colorfulness |
|---|---|---|---|---|---|---|
| Real photos | – | – | – | – | – | 38.5 |
| Grayscale baseline (ab = 0) | – | – | 22.60 | 0.924 | 14.91 | 0.0 |
| Scratch-CNN U-Net | 7.9M | 0.0696 | 23.63 | 0.926 | 12.59 | 18.1 |
| ResNet-50 U-Net, ImageNet encoder (experiment) | 32.5M | 0.0627 | 24.33 | 0.930 | 11.37 | 24.8 |
| ResNet-50 U-Net, CUB encoder | 32.5M | 0.0625 | 24.40 | 0.930 | 11.34 | 24.5 |
| **ResNet-50 U-Net, color bins (final)** | 32.5M | 0.0769 | 22.66 | 0.919 | 13.46 | **38.9** |

- **Both models beat the grayscale baseline:** the ResNet-50 U-Net by **+1.80 dB** PSNR and 3.6 points of MAE, the scratch-CNN U-Net by +1.03 dB. SSIM barely moves (0.924 → 0.930) because the structure comes from the L channel, which every model is given.
- **The pretrained encoder helps:** the ResNet-50 U-Net is 0.8 dB better than the scratch one and better on 65% of the test images. It is also more colorful (24.5 vs 18.1): the scratch model plays even safer.
- **Both are much duller than the real photos** (colorfulness 24.5 and 18.1 vs 38.5): see the best/worst analysis below.
- Training (Habiba, Step 2, Colab T4): about 24 min for the ResNet-50 U-Net; the ImageNet experiment took about 22 min on a Kaggle T4. Evaluating the test set takes about 3 min on a GPU, 30 min on a CPU (the Lab → RGB conversion and SSIM run on the CPU).

![Scratch-CNN U-Net on 8 test birds](figures/color_samples_scratch.png)

**Experiment: does Milestone 1 help colorization?** The ResNet-50 U-Net was trained a second time with the only change being the encoder's starting weights: plain ImageNet instead of our CUB fine-tuned Milestone 1 encoder (same decoder, data, two-stage schedule and 20 epochs).

| Encoder start | Val L1 | Best epoch | Test PSNR | SSIM | MAE | Colorfulness |
|---|---|---|---|---|---|---|
| ImageNet (plain) | 0.0627 | 17 | 24.33 | 0.930 | 11.37 | 24.8 |
| CUB fine-tuned (Milestone 1) | 0.0625 | 20 | 24.40 | 0.930 | 11.34 | 24.5 |

**Answer: no measurable difference.** The val L1 gap (0.0002) is ten times smaller than the noise level of one run on 600 val images (about 0.002), and the test PSNR gap is 0.08 dB. Per image, the CUB encoder wins on 52% of the test images; the two models differ by more than 1 dB on 40% of the images, but in both directions, so it averages out.

Why: the Milestone 1 fine-tuning taught the encoder to **tell species apart** (fine details of shape and pattern). Colorization needs to know **what each region is** (sky, water, branch, plumage) to choose a color, which plain ImageNet features already know. The decoder is also trained from scratch and the encoder is unfrozen in stage 2 in both runs, so both end up adapted to the colorization task anyway. The Milestone 1 knowledge carries over without hurting, but it doesn't add anything for this task.

![ImageNet-encoder experiment: training curves](figures/color_resnet50_imagenet_unet.png)

**Second experiment: can a different loss fix the dull colors?** Our L1 models reach only 64% of the real photos' colorfulness. Why: from the gray input alone, a feather could be red, blue or brown. The model must output one color, and the color with the lowest L1 error over those options is a compromise between them, close to grey. So we retrained the same U-Net (plain ImageNet encoder, same data, schedule and 20 epochs) with the loss of Zhang et al. (ECCV 2016) instead of L1 (`configs/color_resnet50_imagenet_bins.yaml`, `src/data/color_bins.py`, `BinUNetColorizer`, `ColorBinsTask`):
- **Colors as classes.** The ab plane is cut into 10×10 squares; the 220 squares that occur in our train photos are the classes (Zhang et al. found 313 on ImageNet). The model gives a probability to each, at 1/4 resolution (56×56).
- **Rare colors count more.** Each pixel's cross-entropy is weighted by how rare its color is in the train photos: grey (25% of all pixels) gets 0.18, the rarest bright colors about 7.
- **A bold choice.** The final color is the "annealed mean": the probabilities are sharpened (temperature 0.38) and then averaged. A plain average would be dull again; the single most likely bin would be patchy.

| Loss (same U-Net, ImageNet encoder) | Val L1 | Test PSNR | SSIM | MAE | Colorfulness |
|---|---|---|---|---|---|
| L1 regression | 0.0627 | **24.33** | **0.930** | **11.37** | 24.8 |
| Color bins + rebalancing | 0.0769 | 22.66 | 0.919 | 13.46 | **38.9** |
| Real photos | – | – | – | – | 38.5 |

- **The colors are fixed:** colorfulness 38.9, the same as the real photos (38.5), up from 24.8. Per image, the gap to the real colorfulness drops from 16.2 to 12.5.
- **The pixel scores get worse:** -1.7 dB PSNR, now just above the grayscale baseline (22.60). The bins model has the higher PSNR on only 29% of the test images.
- **It depends on the bird.** Split into four groups by how colorful the real photo is, the bins model wins on the most colorful quarter (20.7 vs 20.3 dB) and loses most on the dullest (24.2 vs 28.5 dB). Over the species, its PSNR gain goes with the species' real colorfulness (correlation 0.71). It is better on Prairie and Blue-winged Warblers, American Goldfinch and Indigo Bunting, and worst on grey and brown birds (White-breasted Nuthatch, sparrows, Clark's Nutcracker, Horned Lark: about -3.7 to -4 dB).

![L1 vs color bins on 8 test birds](figures/color_compare_l1_vs_bins.png)
![Where the bins model wins most](figures/color_bins_wins.png)
![Where the bins model loses most](figures/color_bins_loses.png)

- **Wins:** yellow birds come out yellow (Western Meadowlark's chest, Nashville Warbler, Common Yellowthroat), the Green Violetear gets its green background (15.9 → 24.0 dB), the Eared Grebe its chestnut flanks.
- **Losses:** it invents colors where there are none: a bright yellow head on a white Red-legged Kittiwake (30.6 → 16.8 dB), a reddish Green Kingfisher, grey sea and sky painted blue. Grey photos are where "being bold" costs the most.
- Training: val loss flattened after about epoch 15, best at epoch 20; about 20 min on a Kaggle T4.

![Color-bins model: training curves](figures/color_resnet50_imagenet_bins.png)

**Answer:** the loss caused the dull colors, and changing it fixes them, at a cost of 1.7 dB PSNR. The two losses make opposite mistakes: L1 leaves colorful birds dull, the bins loss paints colors onto grey birds. This is the same trade-off as between SIGGRAPH17 (regression) and ECCV16 (bins) in the benchmark. Which one looks better can't be settled with these metrics; it would need people to judge.

**Best and worst images, and the hardest species** (`docs/figures/color_*.png`)
![Worst 5](figures/color_worst5_resnet50.png)
![PSNR per species](figures/color_species_psnr_resnet50.png)

- **The ResNet-50 model's colors are 64% as vivid as the real photos** (colorfulness 24.5 vs 38.5): the "safe colors" effect of the L1 loss that Habiba saw in the val previews, now measured on all 5,794 test images.
- **The worst 5 images (PSNR 9–12 dB) are all very saturated scenes:** an iridescent Green Violetear on a yellow-green background, a Great Crested Flycatcher and a Cedar Waxwing on yellow and orange backgrounds, a Pied-billed Grebe on orange water, a Rufous Hummingbird on a blue sky. The model paints all of them in neutral beige and grey. A strong background color covers most of the pixels, so it costs the most PSNR, and the gray input gives no hint of it (an orange and a blue background can have the same lightness).
- **The hardest species are the most colorful ones:** Scarlet Tanager (about 19.9 dB), Rufous and Ruby-throated Hummingbirds, Magnolia, Blue-winged, Prothonotary and Cape May Warblers, Indigo Bunting, Hooded and Baltimore Orioles (all about 20–21 dB).
- **The easiest species are white and grey seabirds over water or sky:** Pacific Loon (about 30.4 dB), Ivory, Slaty-backed, Glaucous-winged, Western and Ring-billed Gulls, Northern Fulmar, Red-legged Kittiwake, Forster's Tern, Pomarine Jaeger (all above 28 dB). Their real colors are close to gray, so "safe" colors are almost right.
- So yes, bright species are much harder, by about 10 dB between the two ends. This matches the colorfulness gap: the model is good at the common, muted colors (sky, water, brown and grey plumage) and avoids the rare, saturated ones (red, yellow, blue, iridescent green) that identify many species.

**Benchmark** (details in `docs/benchmark.md`, colorization section)

| Model | Test PSNR | SSIM | MAE | Colorfulness |
|---|---|---|---|---|
| Grayscale baseline | 22.60 | 0.924 | 14.91 | 0.0 |
| Zhang et al. ECCV16 | 21.85 | 0.915 | 15.02 | 39.6 |
| Zhang et al. SIGGRAPH17 | 23.62 | 0.925 | 12.35 | 29.4 |
| ResNet-50 U-Net, L1 (ours) | **24.40** | **0.930** | **11.34** | 24.5 |
| **ResNet-50 U-Net, color bins (ours, final)** | 22.66 | 0.919 | 13.46 | 38.9 |

- **Our L1 model has the best PSNR, SSIM and MAE**, 0.8 dB above SIGGRAPH17, even though their models trained on 1.3M ImageNet photos and ours on 5.4k bird photos. Ours specializes in birds and their usual backgrounds.
- **ECCV16 is the most colorful (39.6, as vivid as the real photos) but scores below the gray baseline.** Its class-rebalanced loss pushes toward bright colors on purpose; when the bright color is wrong (grey albatrosses painted orange-brown), it costs more than a dull guess.
- **SIGGRAPH17 sits in between** (regression loss like ours, but more colorful: 29.4 vs 24.5).
- **Our final color-bins model** is as vivid as ECCV16 (38.9 vs 39.6) with a higher PSNR (22.66 vs 21.85), trained on 5.4k bird photos instead of 1.3M ImageNet photos.
- So the pixel metrics rank models by "safe" colors, and colorfulness ranks them the other way. Neither alone says which looks better; that needs people to look (the original Zhang et al. paper used a human "Turing test").


**Final model: the color-bins ResNet-50 U-Net** (`color_resnet50_imagenet_bins_best.pt`). The goal of colorization is believable colors, and it is the only one of our models whose colors are as vivid as the real photos (colorfulness 38.9 vs 38.5; the L1 models reach 18–25). Its yellow warblers come out yellow and its backgrounds green and blue where the L1 models stay beige and grey.
- **Why not by val L1, as in Milestone 1:** the L1 models are trained to minimize exactly that number, so it would always pick them. Val L1, PSNR and MAE all reward the dull "safe" colors that we set out to fix.
- **The cost, reported honestly:** 1.7 dB lower PSNR than the same U-Net with L1 (22.66 vs 24.33), and on grey or white birds it sometimes invents colors (the yellow-headed kittiwake above). The L1 ResNet-50 U-Net with the CUB encoder (24.40 dB) stays the best model by pixel accuracy.
- It uses the plain ImageNet encoder; our experiment showed the CUB encoder makes no measurable difference for colorization.

**Problems**
- The first version of `save_color_grid` drew each row label three times (once per column), and the extra width for the labels was computed but not used. Fixed.
- Zhang et al.'s code imports IPython, which isn't in our environment; the import error was first reported as "code missing". `load_zhang` now only says that when the folder is really missing, and `ipython` is in `requirements.txt`.
- On a CPU, the Zhang et al. models take about 1 s per image (over 3 hours for the test set), and our metrics about 0.2 s per image, because Lab → RGB and SSIM run on the CPU. The benchmark and the experiment run on Kaggle.

### Step 4 — Caption decoders and training (Nouran)

**What I did**
- `src/models/feature_cache.py`: the frozen encoder (our fine-tuned ResNet-50) runs once over train / val / test and saves the 7×7 = 49 regions × 2048 features in float16 to `outputs/features/cls_resnet50_finetune_best_<split>.pt`, together with the cleaned captions. `CachedCaptionDataset` reads them (train: one random caption per image per epoch; val: all ~6,000 (image, caption) pairs in a fixed order; eval: all references).
- `src/models/captioner.py`: two decoders with the same interface, `forward(features, captions_in) -> logits` and `generate(features, max_len) -> (ids, attention)`, plus greedy decoding.
  - **LSTM with soft attention** (Show, Attend and Tell): attention over the 49 regions at every word, a gated context vector, and an LSTM state started from the mean of the regions. 6.73M parameters.
  - **Transformer decoder:** 3 layers, 8 heads, d = 512, pre-norm; masked self-attention over the words, cross-attention over the regions, learned word and region position embeddings. 14.92M parameters.
  - Both start with a linear layer (2048 → 512) + LayerNorm, so another encoder (for example the 512-d scratch CNN) can be plugged in.
- `CaptioningTask` (`src/training/tasks.py`): teacher forcing, cross-entropy that ignores `<pad>`, label smoothing 0.1, gradient clipping, early stopping on val loss. Five val captions per epoch are saved to MLflow (`sample_captions/`).
- A small change to the shared trainer: a `before_step` hook (does nothing by default) so a task can clip gradients after `backward()`.
- `python -m src.cli train --task captioning --config configs/cap_lstm_attention.yaml` (and `cap_transformer.yaml`) caches the features if they are missing, then trains.
- Tests in `tests/test_captioner.py` (decoder shapes, greedy decoding, no look-ahead in the causal mask, cached dataset, task loss, one training epoch). I also fixed one Milestone 1 test for Windows user folders with a space in the name.

**Settings** (Colab T4, mixed precision, AdamW with a cosine schedule, batch size 64, weight decay 1e-4, label smoothing 0.1)

| | LSTM + attention | Transformer |
|---|---|---|
| Learning rate | 4e-4 | 2e-4 |
| Gradient clip | 5.0 | 1.0 |
| Dropout | 0.3 | 0.1 |
| Max epochs / early-stopping patience | 30 / 5 | 30 / 5 |
| Epochs run | 30 | 30 |

**Why**
- *Cached features:* the encoder is frozen, so it gives the same features every time. Computing them once makes the decoder epochs fast, which makes 30 epochs of training affordable.
- *What caching costs:* no image augmentation, since there is one feature map per image from the plain resize + center crop. The encoder was also fine-tuned on the train images, so its train features may be cleaner than val/test features. The decoder still sees a different caption of each image every epoch. In practice the curves show no train/val gap.
- *Val loss on all 10 captions:* a random caption per epoch would make the val loss jump around.
- *Plain cross-entropy for the reported loss:* the train and val curves are comparable, and exp(loss) is the perplexity.
- *Label smoothing 0.1:* the 10 captions of an image use different words, so the model should not be 100% sure about one word.
- *Pre-norm Transformer and gradient clip 1.0:* more stable without a warm-up schedule.
- *Shared interface for both decoders:* the evaluation, beam search and `predict` in Step 5 work with either one.

**Results** (validation set; both decoders trained on the frozen ResNet-50 features)

| Decoder | Params | Epochs | Best epoch | Train loss (last epoch) | Best val loss | Val perplexity | Val word accuracy |
|---|---|---|---|---|---|---|---|
| LSTM + attention | 6.73M | 30 | 29 | ≈ 1.99 | 1.979 | 7.2 | 54.5% |
| Transformer | 14.92M | 30 | 30 | ≈ 2.10 | 2.066 | 7.9 | 52.0% |

(Train losses are read from the curves.)

- The LSTM with attention reaches a lower val loss than the Transformer (1.979 vs 2.066) with less than half the parameters. This is one run per decoder, so the 0.09 difference is small and not proof that one architecture is better.
- Train and val loss end almost equal for both decoders, so there is no overfitting. The train/val gap we expected from caching features of images the encoder was fine-tuned on does not show up.
- Early stopping did not trigger. The best epochs are the last ones, but both val curves are almost flat after epoch 20, so the cosine schedule (learning rate near zero at the end) and model capacity limit the result more than the number of epochs.
- Word accuracy is the share of next words predicted correctly under teacher forcing (the real previous words are given). It is not a caption score: BLEU, CIDEr and the other metrics come from Step 5.

![LSTM with attention: training curves](figures/cap_lstm_attention.png)
![Transformer: training curves](figures/cap_transformer.png)


### Step 5 — Caption decoding, evaluation, experiment, benchmark and predict (Abdallah)

**What I did**
- **Beam search** for both decoders: `generate(features, max_len, method="beam", beam_size=k)` in `src/models/captioner.py`. One shared function, `beam_search()`, works for both: each decoder only gives it a `beam_step` (one word further for all beams at once) and a `beam_start`. Finished captions are compared by their average log-probability per word (length normalization). With `beam_size=1` it gives exactly the greedy captions (tested).
- **Metrics** in `src/evaluation/caption_metrics.py`: BLEU-1 to BLEU-4, METEOR, ROUGE-L and CIDEr from `pycocoevalcap` (the official COCO caption evaluation code), every caption against **all 10 references** of its image. Plus three numbers of our own: vocabulary used, share of captions copied word for word from a train caption, and mean caption length. `score_captions(generated, references)` scores the captions of **any** captioner, ours or BLIP, with the same code.
- **Val BLEU-4 during training:** `CaptioningTask` now writes greedy captions for all 600 val images every epoch and logs `val/bleu4` to MLflow. `train.monitor: bleu4` in a config picks the best epoch and stops early on it instead of the val loss (the default stays `loss`, so Step 4's runs are unchanged).
- `analyze --task caption --checkpoint <ckpt>`: the test set with greedy, beam 3 and beam 5 (`metrics.json`), every generated caption next to a reference and its CIDEr (`captions.csv`), and figures: sample captions, the best and worst captions by CIDEr, and (LSTM) attention maps.
- `predict --task caption --image bird.jpg --checkpoint <ckpt> --beam 3 [--attention]`: prints the caption; with `--attention` saves one heatmap per word. It needs the decoder checkpoint, the Milestone 1 encoder it was trained on and `configs/vocab.json`, not the dataset. The encoder and its preprocessing come from the same function as the feature cache (`load_frozen_encoder`), so a new photo is prepared exactly like the training images.
- `benchmark --task caption`: BLIP-base zero-shot on the same test images (`src/models/external_captioners.py`).
- Experiment config `configs/cap_lstm_attention_scratch.yaml`: the LSTM decoder on the scratch-CNN features.
- Tests: 5 for beam search (format, beam 1 = greedy, and a toy decoder where greedy picks the wrong first word and beam search doesn't), 8 for the metrics on hand-written captions (`tests/test_caption_metrics.py`), 2 for val BLEU-4 and the experiment config.
- `notebooks/06_captioning_eval_kaggle.ipynb` runs the GPU parts on Kaggle.

**The metrics.** All of them compare the generated caption with the 10 human captions of the image; a caption that says what any of the 10 people said, in their words, scores well.

| Metric | What it measures | Range |
|---|---|---|
| BLEU-n | Precision of word sequences: the share of the caption's 1-, 2-, 3-, 4-word sequences found in a reference, with a penalty for being shorter than the references. Computed over the whole test set (corpus BLEU). BLEU-4 is the usual one. | 0–1 |
| METEOR | Matches words one to one with the best reference, also by stem ("wing" = "wings") and synonym; mixes precision and recall and penalizes scrambled word order. Runs the original METEOR 1.5 Java program. | 0–1 |
| ROUGE-L | Longest common subsequence with the references (same order, gaps allowed): how much of the sentence structure matches. | 0–1 |
| CIDEr(-D) | Consensus with the references, with every n-gram weighted by TF-IDF: phrases that every CUB caption has ("this bird has") count little, phrases specific to this image ("yellow crown") count a lot. The main metric of captioning papers. | 0–10 |
| Vocabulary used | Different words in all generated test captions (our vocabulary has 1,191). Low = the model repeats the same few safe phrases. | |
| Copied | Share of generated captions that are exactly a train caption. High = memorizing instead of describing. | 0–1 |

- Words are split with our own `tokenize()` (lowercase, no punctuation), the same as the vocabulary, for the references and every captioner alike, instead of COCO's Java tokenizer.
- CUB captions are very formulaic ("this bird has a … and a …"), so BLEU and ROUGE-L are high even for a vague caption. **CIDEr is the fairest single number**, because it gives little weight to phrases every caption has, but it can be fooled by templates too (see "How much do these scores mean?").

**Results** (test set, 5,794 images, all 10 references)

| Decoder | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Words used | Different captions | Copied from train |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LSTM + attention | greedy | 0.919 | 0.799 | 0.663 | 0.532 | 0.325 | 0.638 | 0.505 | 61 | 857 | 23% |
| **LSTM + attention (final)** | **beam 3** | 0.922 | 0.840 | 0.756 | 0.677 | 0.402 | 0.754 | 0.801 | 45 | 117 | 99.6% |
| LSTM + attention | beam 5 | 0.923 | 0.840 | 0.756 | 0.676 | 0.403 | 0.755 | **0.804** | 36 | 105 | 99.8% |
| Transformer | greedy | 0.899 | 0.773 | 0.636 | 0.504 | 0.320 | 0.624 | 0.471 | 52 | 915 | 21% |
| Transformer | beam 3 | 0.917 | 0.839 | 0.758 | **0.679** | 0.400 | 0.753 | 0.780 | 31 | 80 | 99.1% |
| Transformer | beam 5 | 0.918 | 0.839 | 0.757 | 0.678 | 0.400 | 0.753 | 0.782 | 31 | 80 | 99.1% |

- **Beam search scores higher than greedy** on every metric, for both decoders. Image by image, the LSTM's beam 3 caption has a higher CIDEr than its greedy caption on 66% of the test images, the same on 5% and a lower one on 29%.
- **Beam 3 and beam 5 are the same** within 0.004 on every metric.
- **The two decoders are close.** With beam 3 the LSTM is ahead on CIDEr (0.801 vs 0.780), the Transformer by 0.002 on BLEU-4.
- **Time** for the whole test set on a Kaggle T4, with the features cached: greedy 2 s (LSTM) and 19 s (Transformer), beam 3 1.8 min and 5.3 min. The Transformer is slower because it rereads all the words so far at every step.

**How much do these scores mean?** Beam search writes almost only captions that exist word for word in train: 87% of the LSTM's beam 3 captions contain "wings that are". The four most common ones ("this bird has wings that are brown / black / grey and has a white belly", "… black and has a yellow belly") cover 58% of the test set. So we scored some captions that don't come from a model, with the same `score_captions`:

| Captions (test set, 10 references) | BLEU-4 | METEOR | CIDEr |
|---|---|---|---|
| The same sentence for every image: "this bird has wings that are brown and has a white belly" | 0.576 | 0.344 | 0.400 |
| LSTM beam 3, captions shuffled between images | 0.538 | 0.329 | 0.316 |
| LSTM greedy | 0.532 | 0.325 | 0.505 |
| LSTM beam 3 | 0.677 | 0.402 | 0.801 |
| A human caption (the 1st reference, scored against the other 9) | 0.232 | 0.270 | 0.229 |

- **The model does look at the image:** giving each caption to a random image drops CIDEr from 0.801 to 0.316.
- **But a large part of the score is the template.** One fixed sentence gets a higher BLEU-4 than our greedy captions, and a real human caption scores far below our model. A high score here means "sounds like the most common CUB caption and gets the colors right", not "describes the bird better than a person".

The reason is in the references. The 10 captions of an image are two different sets: references 1–5 are free descriptions (0.1% contain "wings that are", and 2–11% appear more than once in the test captions), while references 6–10 are much more repetitive (15–24% and 29–33%). The dataset doesn't say why. Scored on each half separately:

| CIDEr (test set) | References 1–5 | References 6–10 | All 10 |
|---|---|---|---|
| The same sentence for every image | 0.086 | 0.668 | 0.400 |
| LSTM greedy | **0.441** | 0.557 | 0.505 |
| LSTM beam 3 | 0.219 | **1.236** | 0.801 |
| Transformer greedy | 0.425 | 0.503 | 0.471 |
| Transformer beam 3 | 0.191 | 1.217 | 0.780 |

**Beam search wins only because of the repetitive half. On the free descriptions, greedy is twice as good.** Beam search looks for the most *probable* sentence, and the most probable sentence is the template; the free descriptions are all different, so each of them has a low probability. The 600 val images show the same (LSTM, references 1–5: greedy 0.429, beam 3 0.236; references 6–10: 0.557 and 1.174).

**Experiment: scratch CNN vs ResNet-50 features.** The same LSTM decoder, training settings and 30 epochs; only the frozen encoder changes.

| Encoder (Milestone 1 accuracy) | Feature size | Val loss | Greedy BLEU-4 | Greedy CIDEr | Beam 3 BLEU-4 | Beam 3 METEOR | Beam 3 CIDEr | Different captions (greedy / beam 3) |
|---|---|---|---|---|---|---|---|---|
| Scratch CNN (40.2%) | 49 × 512 | 2.025 | 0.484 | 0.389 | 0.665 | 0.392 | 0.729 | 232 / 44 |
| ResNet-50 fine-tuned (82.9%) | 49 × 2048 | **1.979** | **0.532** | **0.505** | **0.677** | **0.402** | **0.801** | **857 / 117** |

**Answer: yes, the better encoder helps, but much less than in classification.** CIDEr improves by 0.12 with greedy and 0.07 with beam 3, and the captions are more varied. With beam 3 the two models write the *same* caption for 54% of the test images; ResNet-50 is better on 28% and worse on 18%. A CUB caption mostly needs the main colors of the wings, belly and crown, and even the scratch CNN sees those. Telling 200 species apart needs finer details, which is where ResNet-50 is twice as good.

The run also logged val BLEU-4 every epoch. The val loss improved until the end (best epoch 29 of 30), while greedy val BLEU-4 went up and down between 0.46 and 0.51 from epoch 5 on. It is too noisy on 600 images to pick the best epoch, so we kept the val loss for that.

![Training curves of the scratch-CNN experiment](figures/cap_lstm_attention_scratch.png)

**Captions: good and bad cases** (LSTM, greedy and beam 3, with 3 of the 10 references)

![Test birds with their captions](figures/cap_samples_lstm.png)

![The 6 best captions by CIDEr](figures/cap_best_lstm.png)

![The 6 worst captions by CIDEr](figures/cap_worst_lstm.png)

- **Works:** birds with one or two strong colors, such as Blue Jay ("wings that are blue and has a white belly", CIDEr 4.57), Pileated Woodpecker ("wings that are black and has a red crown") and Scott Oriole ("wings that are black and has a yellow belly").
- **Doesn't work:**
  - What doesn't fit the template is lost: the Ringed Kingfisher's red-brown belly becomes "white", and the Green Kingfisher is described without any green.
  - Greedy repeats itself: "this bird has a brown crown a white belly and a brown crown". 11% of its captions name the same body part twice; none of the beam 3 captions do.
- **The metric is also wrong sometimes.** Five of the six worst captions (CIDEr 0.00) are all-black birds described as "wings that are black and has a thick bill". That is a fair description, but none of the people wrote it in those words.

**Attention maps (explainability).** One heatmap per word: the 49 attention weights, stretched over the image.

![Attention maps for a Blue Jay](figures/cap_attention_blue_jay.png)

![Attention maps for a Brewer Blackbird](figures/cap_attention_blackbird.png)

- The attention is on the right part for the words that describe the bird: "wings" and "blue" on the Blue Jay's wing, "white" on its breast and belly, "thick" and "bill" on the Blackbird's head.
- For words that need no image ("and", "has", `<eos>`) it moves to the background. The decoder already knows those words from the sentence.
- The maps are coarse: 7×7 regions, so one region covers 32×32 pixels. They show where the decoder looked, not proof of why it chose the word.

**Benchmark.** BLIP-base, not trained on CUB, on the same test images with the same metrics: BLEU-4 0.078, METEOR 0.133, CIDEr 0.037. Its most common caption is "a small bird perched on a branch of a tree": it describes the scene, while CUB captions describe the bird's parts and colors. The only published CUB scores we found (Hendricks et al., ECCV 2016) use 5 references per image; against 5 references our greedy LSTM is at about their level. Details in `docs/benchmark.md`.

**Final model and decoding: LSTM with attention (`cap_lstm_attention_best.pt`), beam 3.** Chosen on the 600 **val** images, not on the test set:

| Val, 10 references | BLEU-4 | METEOR | CIDEr |
|---|---|---|---|
| LSTM greedy | 0.523 | 0.320 | 0.500 |
| **LSTM beam 3** | 0.669 | 0.397 | 0.774 |
| LSTM beam 5 | 0.673 | 0.401 | **0.781** |
| Transformer greedy | 0.499 | 0.319 | 0.460 |
| Transformer beam 3 | 0.678 | 0.398 | 0.762 |
| Transformer beam 5 | **0.679** | 0.399 | 0.765 |

- **LSTM over Transformer:** nearly a tie, but the LSTM has the better val CIDEr and val loss (1.979 vs 2.066), less than half the parameters (6.7M vs 14.9M), about a third of the decoding time, and it gives attention maps.
- **Beam 3 over greedy:** better on every metric with all 10 references, which is the evaluation we fixed before starting, and no repeated phrases like "a brown crown … and a brown crown".
- **Beam 3 over beam 5:** the difference (0.007 CIDEr on 600 images) is too small to matter, so we took the smaller beam.
- **The price** is varied captions. For more detailed ones, use greedy: `predict --task caption ... --beam 1`.

**Problems and limitations**
- The captions follow a few templates (see above). Ideas to try next: train only on references 1–5, penalize very common captions during beam search, or sample the next word instead of taking the most probable one.
- Every model had its best val loss at epoch 29 or 30 of 30, so a longer training might still help a little. The scratch run's curve is almost flat by then.
- METEOR needs Java. Without it `score_captions` prints a message and skips METEOR.
- The `Meteor` class of `pycocoevalcap` 1.2 has no `close()`; the Java program stops when the object is deleted.
- On Kaggle the checkpoints dataset was not mounted at `/kaggle/input/<name>/`, so the notebook now searches for the `.pt` files.
- In MLflow there are two `analyze_cap_lstm_attention_best` runs: the older one is the notebook's quick check on 50 images. Use the newer one.
