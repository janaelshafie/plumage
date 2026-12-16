# Plumage

CSE 485 / 488 project on the **CUB-200-2011** bird dataset (200 species, ~11.8k images, 10 captions per image).
- **Milestone 1:** data analysis (EDA) and bird species classification, with a CNN trained from scratch, a fine-tuned ResNet-50, hyperparameter tuning and Grad-CAM.
- **Milestone 2:** image colorization (U-Net) and image captioning (LSTM with attention, Transformer).

The final report is [Team_03_Report_Final.pdf](Team_03_Report_Final.pdf). The team plans are in [MILESTONE1_PLAN.md](MILESTONE1_PLAN.md) and [MILESTONE2_PLAN.md](MILESTONE2_PLAN.md).

![Grad-CAM: scratch CNN vs ResNet-50](docs/figures/gradcam_scratch_vs_resnet50.png)
*Grad-CAM on test images. Left: input. Middle: the scratch CNN. Right: the fine-tuned ResNet-50, which looks at the bird instead of the background.*

## Results (test set, 5,794 images)

**Classification**

| Model | Config | Test accuracy | Macro F1 |
|---|---|---|---|
| CNN from scratch | `configs/cls_scratch.yaml` | 40.2% | 38.8% |
| ResNet-50, frozen backbone | `configs/cls_resnet50_frozen.yaml` | 64.3% | 64.0% |
| **ResNet-50, fine-tuned (final)** | `configs/cls_resnet50_finetune.yaml` | **82.9%** | **82.9%** |
| ResNet-50, tuned lr / weight decay | `configs/cls_resnet50_tuned.yaml` | 81.8% | 81.8% |

**Colorization** (colorfulness of the real photos: 38.5)

| Model | Config | PSNR (dB) | Colorfulness |
|---|---|---|---|
| Gray photo (baseline) | – | 22.60 | 0.0 |
| Scratch-CNN U-Net, L1 | `configs/color_scratch_unet.yaml` | 23.63 | 18.1 |
| ResNet-50 U-Net, L1 | `configs/color_resnet50_unet.yaml` | **24.40** | 24.5 |
| **ResNet-50 U-Net, color bins (final)** | `configs/color_resnet50_imagenet_bins.yaml` | 22.66 | **38.9** |

**Captioning** (10 reference captions per image, beam 3)

| Model | Config | BLEU-4 | CIDEr |
|---|---|---|---|
| **LSTM with attention (final)** | `configs/cap_lstm_attention.yaml` | 0.677 | **0.801** |
| Transformer | `configs/cap_transformer.yaml` | **0.679** | 0.780 |

The comparison with published results is in [docs/benchmark.md](docs/benchmark.md), and the full notes are in [docs/report_notes.md](docs/report_notes.md).

## Setup

```bash
git clone <repo-url> plumage
cd plumage
pip install -r requirements.txt
```

On your own machine you can make a virtual environment first (`python -m venv .venv`, then activate it).
On Colab/Kaggle just run the `pip install`.

The dataset (~1.2 GB) downloads automatically into `data/hf_cache/` the first time you run a command.

### Trained models

Checkpoints are on the [team Google Drive](https://drive.google.com/drive/folders/1zJYYXlhsT4l6GQdlGnRlr-F0Bm7oV5Wq).

Put them in `outputs/checkpoints/`:
- `cls_resnet50_finetune_best.pt`: the final ResNet-50
- `scratch_cnn-baseline_best.pt`: the CNN from scratch
- `color_resnet50_imagenet_bins_best.pt`: the final colorizer
- `cap_lstm_attention_best.pt`: the final captioner (it also needs `cls_resnet50_finetune_best.pt`, its encoder)

## How to run

```bash
# Data analysis: figures go to outputs/figures/eda/
python -m src.cli eda --config configs/base.yaml

# Train: checkpoint goes to outputs/checkpoints/<config name>_best.pt, curves to outputs/figures/curves/
python -m src.cli train --task classification --config configs/cls_scratch.yaml
python -m src.cli train --task classification --config configs/cls_resnet50_finetune.yaml

# Hyperparameter search (4 short trials each): results go to outputs/tuning/<method>.json
python -m src.cli tune --task classification --method grid   --config configs/cls_resnet50_finetune.yaml
python -m src.cli tune --task classification --method random --config configs/cls_resnet50_finetune.yaml

# Predict one image: prints the top-5 species; --gradcam saves a heatmap to outputs/predictions/
python -m src.cli predict --task classification --image path/to/bird.jpg --checkpoint outputs/checkpoints/cls_resnet50_finetune_best.pt --gradcam

# Error analysis on the test set: the 5 most confused species pairs plus Grad-CAM on correct
# and wrong predictions. --compare adds a second model on the same images. Output: outputs/analysis/
python -m src.cli analyze --task classification --checkpoint outputs/checkpoints/scratch_cnn-baseline_best.pt --compare outputs/checkpoints/cls_resnet50_finetune_best.pt

# --- Colorization ---
# The first two need the Milestone 1 checkpoints; the last two start from ImageNet weights
python -m src.cli train --task colorization --config configs/color_resnet50_unet.yaml
python -m src.cli train --task colorization --config configs/color_scratch_unet.yaml
python -m src.cli train --task colorization --config configs/color_resnet50_imagenet_unet.yaml
python -m src.cli train --task colorization --config configs/color_resnet50_imagenet_bins.yaml
# Color one photo: saves gray | colorized | original to outputs/predictions/
python -m src.cli predict --task colorization --image path/to/bird.jpg --checkpoint outputs/checkpoints/color_resnet50_imagenet_bins_best.pt
# Test metrics and figures, and the comparison with Zhang et al.
python -m src.cli analyze --task colorization --checkpoint outputs/checkpoints/color_resnet50_imagenet_bins_best.pt
git clone https://github.com/richzhang/colorization external/colorization
python -m src.cli benchmark --task colorization

# --- Captioning --- (training saves the encoder features first; METEOR needs Java)
python -m src.cli train --task caption --config configs/cap_lstm_attention.yaml
python -m src.cli train --task caption --config configs/cap_transformer.yaml
# Describe one photo; --beam 1 = greedy, --attention saves one heatmap per word
python -m src.cli predict --task caption --image path/to/bird.jpg --checkpoint outputs/checkpoints/cap_lstm_attention_best.pt --beam 3 --attention
python -m src.cli analyze --task caption --checkpoint outputs/checkpoints/cap_lstm_attention_best.pt
python -m src.cli benchmark --task caption

# Quick tests (no internet or dataset needed)
python -m pytest
```

`predict` only needs the checkpoint(s) and the image, not the dataset. Training on a CPU is slow (about 16 min per epoch), so we trained on a Kaggle/Colab T4 GPU.

All runs are saved with MLflow. To see them:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### On Colab

```bash
!git clone <repo-url> plumage
%cd plumage
!pip install -q -r requirements.txt
!python -m pytest -q
!python -m src.cli eda --config configs/base.yaml
```

Choose a GPU runtime (Runtime → Change runtime type → T4) before training.

## Data split

| Split | Images | Used for |
|-------|--------|----------|
| train | 5,389 | training |
| val   | 600 (3 per class, taken from the train set) | choosing models and hyperparameters |
| test  | 5,794 | final evaluation only |

The val images are saved in `configs/splits/val_indices.json` so everyone uses the same ones.
5 duplicate images found by the EDA are removed from train (`data.exclude_train_files` in `configs/base.yaml`).

## Folders

```
configs/      settings for each run (YAML), the val split and the 200 species names
notebooks/    experiments only
docs/         report notes, benchmark, references, figures
src/
  cli.py          all commands start here
  data/           dataset, split, transforms, caption cleaning
  models/         CNN encoders (scratch, ResNet-50) and classifier
  training/       training loop and hyperparameter search
  evaluation/     metrics and confused species pairs
  visualization/  EDA plots, training curves, Grad-CAM
  utils/          config, seed, MLflow
tests/        quick tests
outputs/      figures, checkpoints, analysis (not on GitHub)
```
