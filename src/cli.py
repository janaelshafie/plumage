"""Command line interface. Every part of the project is run from here.

    python -m src.cli eda     --config configs/base.yaml
    python -m src.cli train   --task classification --config configs/cls_scratch.yaml
    python -m src.cli tune    --task classification --method grid --config configs/cls_resnet50_finetune.yaml
    python -m src.cli predict --task classification --image bird.jpg --checkpoint best.pt --gradcam
    python -m src.cli analyze --task classification --checkpoint scratch.pt --compare resnet50.pt
    python -m src.cli predict   --task colorization --image bird.jpg --checkpoint color_resnet50_imagenet_bins_best.pt
    python -m src.cli analyze   --task colorization --checkpoint color_resnet50_imagenet_bins_best.pt --n-examples 8
    python -m src.cli analyze   --task colorization --checkpoint <model>.pt --compare <other>.pt   (side by side)
    python -m src.cli benchmark --task colorization --config configs/color_resnet50_unet.yaml
    python -m src.cli predict   --task caption --image bird.jpg --checkpoint cap_lstm_attention_best.pt --beam 3 --attention
    python -m src.cli analyze   --task caption --checkpoint cap_lstm_attention_best.pt
    python -m src.cli benchmark --task caption --config configs/cap_lstm_attention.yaml

Each task's commands are listed in TASKS (bottom of the file). Milestone 2 adds
--task colorization and --task captioning (or its short name: caption).
"""

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")  # save figures to files without opening windows

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from src.data.captions import Vocabulary
from src.data.color import rgb_to_lab
from src.data.cub_dataset import CUBDataset, load_cub
from src.data.dataloaders import build_color_dataloaders, build_dataloaders
from src.data.transforms import denormalize, get_eval_transforms, get_mean_std
from src.data.text import clean_captions
from src.evaluation.caption_metrics import METRICS, generate_captions, score_captions
from src.evaluation.color_metrics import evaluate_colorizer, gray_colorize, to_rgb
from src.evaluation.metrics import evaluate, most_confused_pairs
from src.models.captioner import build_captioner, load_captioner
from src.models.classifier import build_model, load_checkpoint
from src.models.colorizer import build_colorizer, load_colorizer
from src.models.external_colorizers import load_zhang, zhang_colorize
from src.models.external_captioners import blip_captions, load_blip
from src.models.feature_cache import (build_caption_loaders, encode_regions, ensure_features, get_split,
                                      load_features, load_frozen_encoder)
from src.training.tasks import CaptioningTask, ColorBinsTask, ColorizationTask
from src.training.trainer import run_epoch, train_model, train_two_stage
from src.training.tuning import grid_search, random_search
from src.utils.config import get_device, load_config, set_seed
from src.utils.tracking import log_file, log_folder, log_metrics, start_run
from src.visualization.caption_plots import save_attention_figure, save_caption_examples
from src.visualization.color_plots import plot_species_scores, save_color_comparison, save_color_grid
from src.visualization.curves import plot_training_curves
from src.visualization.eda_plots import run_eda
from src.visualization.gradcam import GradCAM, overlay, save_gradcam_figure, save_image_grid


def eda_command(args, cfg):
    summary, out_dir = run_eda(cfg)
    print(f"Saved figures and summary.json to {out_dir}")
    print(f"CUB train mean/std: {summary['channel_stats_train']}")

    with start_run(cfg, "eda"):
        log_metrics({
            "train/imbalance_ratio": summary["class_balance"]["train"]["imbalance_ratio"],
            "test/imbalance_ratio": summary["class_balance"]["test"]["imbalance_ratio"],
            "duplicates/train_train": summary["duplicates"]["train_train_pairs"],
            "duplicates/train_test": summary["duplicates"]["train_test_pairs"],
            "captions/vocab_clean": summary["captions"]["vocab_clean"],
        })
        log_folder(out_dir)


def train_classification(args, cfg):
    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    model = build_model(cfg)
    # Name the run after the config file (e.g. "cls_resnet50_frozen"), so two configs
    # with the same encoder don't overwrite each other's checkpoint and curves.
    run_name = os.path.splitext(os.path.basename(args.config))[0]

    with start_run(cfg, run_name):
        history, checkpoint_path = train_model(model, train_loader, val_loader, cfg, run_name)

        curves_path = os.path.join(cfg["output_dir"], "figures", "curves", run_name + ".png")
        plot_training_curves(history, curves_path)
        log_file(curves_path)
        log_file(checkpoint_path)

        # Load the best epoch's weights and evaluate once on the test set.
        device = get_device()
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        results = evaluate(model, test_loader, device, cfg["data"]["num_classes"])

        log_metrics({
            "test/accuracy": results["accuracy"],
            "test/top5_accuracy": results["top5_accuracy"],
            "test/macro_precision": results["macro_precision"],
            "test/macro_recall": results["macro_recall"],
            "test/macro_f1": results["macro_f1"],
        })
        print(f"Test accuracy {results['accuracy']:.3f}, macro F1 {results['macro_f1']:.3f}")


def train_colorization(args, cfg):
    """Milestone 2: train the U-Net colorizer in two stages (see train_two_stage), save the
    best checkpoint, the curves and a grid of val predictions every few epochs."""
    train_loader, val_loader, test_loader = build_color_dataloaders(cfg)
    model = build_colorizer(cfg)
    run_name = os.path.splitext(os.path.basename(args.config))[0]   # e.g. "color_resnet50_unet"

    # The same val images in every preview grid, so the epochs can be compared.
    train_cfg = cfg["train"]
    val_set = val_loader.dataset
    pairs = [val_set[i] for i in range(min(train_cfg["preview_images"], len(val_set)))]
    preview = (torch.stack([L for L, _ in pairs]), torch.stack([ab for _, ab in pairs]))
    preview_dir = os.path.join(cfg["output_dir"], "figures", "colorization", run_name)
    # model.output "bins": colorization as classification over color bins (Step 3, second experiment).
    task_class = ColorBinsTask if cfg["model"].get("output", "ab") == "bins" else ColorizationTask
    task = task_class(preview, preview_dir, train_cfg["preview_every"])

    n_params = sum(p.numel() for p in model.parameters())
    n_decoder = sum(p.numel() for p in model.decoder_parameters())
    print(f"{run_name}: {n_params / 1e6:.1f}M parameters ({n_decoder / 1e6:.1f}M in the decoder)")

    with start_run(cfg, run_name):
        log_metrics({"params/total": n_params, "params/decoder": n_decoder})
        start = time.time()
        history, checkpoint_path, unfreeze_epoch = train_two_stage(
            model, train_loader, val_loader, cfg, run_name, task)
        log_metrics({"time/train_min": (time.time() - start) / 60})

        curves_path = os.path.join(cfg["output_dir"], "figures", "curves", run_name + ".png")
        marks = {unfreeze_epoch: "encoder unfrozen"} if unfreeze_epoch else None
        plot_training_curves(history, curves_path, marks)
        log_file(curves_path)

        # Best epoch's weights on the test set, once (Step 3 adds PSNR, SSIM, ... and the figures).
        device = get_device()
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        test_metrics = run_epoch(model, test_loader, task, device)
        # The L1 models' loss is the L1; the bins model logs its L1 separately as "l1".
        test_l1 = test_metrics.get("l1", test_metrics["loss"])
        log_metrics({"test/l1": test_l1, "best_epoch": checkpoint["epoch"]})
        print(f"Best epoch {checkpoint['epoch']}, val L1 {checkpoint.get('val_l1', checkpoint['val_loss']):.4f}, "
              f"test L1 {test_l1:.4f}")
        print(f"Checkpoint: {checkpoint_path}\nPreview grids: {preview_dir}")


def colorize_items(model, dataset, indices, device):
    """Colorize a few dataset items. Returns (L, predicted ab, real ab) on the CPU."""
    items = [dataset[int(i)] for i in indices]
    L = torch.stack([L for L, _ in items])
    ab = torch.stack([ab for _, ab in items])
    with torch.no_grad():
        pred = model(L.to(device)).float().cpu()
    return L, pred, ab


def analyze_colorization(args, cfg):
    """Test-set evaluation of one colorization checkpoint: PSNR, SSIM, MAE, colorfulness,
    a per-image table, and figures (samples, best and worst 5, PSNR per species)."""
    device = get_device()
    model, model_cfg = load_colorizer(args.checkpoint, device)
    model_name = file_stem(args.checkpoint)
    out_dir = os.path.join(cfg["output_dir"], "analysis", model_name)
    os.makedirs(out_dir, exist_ok=True)
    class_names = load_class_names(cfg)

    # The checkpoint's own config: same test images and preprocessing as in training.
    _, _, test_loader = build_color_dataloaders(model_cfg)
    test_set = test_loader.dataset
    print(f"Evaluating {model_name} on {len(test_set)} test images...")
    start = time.time()
    summary, rows = evaluate_colorizer(model, test_loader, device)
    minutes = (time.time() - start) / 60

    # One row per test image (loader order = test_set order, because shuffle=False).
    labels = np.array(test_set.hf_data["label"])[test_set.indices]
    table = pd.DataFrame(rows)
    table["species"] = [class_names[c] for c in labels]
    table.to_csv(os.path.join(out_dir, "per_image.csv"), index_label="test_index")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    report = {"model": model_name, "test": summary,
              "val_l1": checkpoint.get("val_l1", checkpoint["val_loss"]),
              "val_loss": checkpoint["val_loss"], "best_epoch": checkpoint["epoch"],
              "params_millions": sum(p.numel() for p in model.parameters()) / 1e6,
              "eval_minutes": minutes}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)

    # Figures. Samples spread evenly over the test set (= over the species, which are in order).
    samples = np.linspace(0, len(test_set) - 1, args.n_examples).astype(int)
    sample_labels = [table.species[i] for i in samples]
    L, pred, ab = colorize_items(model, test_set, samples, device)
    save_color_grid(L, pred, ab, os.path.join(out_dir, "samples.png"), title=model_name,
                    row_labels=sample_labels)

    order = table["psnr"].sort_values().index          # test indices, lowest PSNR first
    for kind, indices in [("worst", order[:5]), ("best", order[::-1][:5])]:
        row_labels = [f"{table.species[i]}\nPSNR {table.psnr[i]:.1f} dB" for i in indices]
        save_color_grid(*colorize_items(model, test_set, indices, device),
                        os.path.join(out_dir, f"{kind}5.png"),
                        title=f"{model_name}: {kind} 5 by PSNR", row_labels=row_labels)

    plot_species_scores(table.groupby("species")["psnr"].mean().to_dict(),
                        os.path.join(out_dir, "species_psnr.png"))

    if args.compare:   # the same sample birds colorized by a second colorization checkpoint
        other, _ = load_colorizer(args.compare, device)
        other_name = file_stem(args.compare)
        _, other_pred, _ = colorize_items(other, test_set, samples, device)
        save_color_comparison(L, [(other_name, other_pred), (model_name, pred)], ab,
                              os.path.join(out_dir, f"compare_{other_name}.png"),
                              row_labels=sample_labels)

    with start_run(model_cfg, "analyze_" + model_name):
        log_metrics({f"test/{name}": value for name, value in summary.items()})
        log_folder(out_dir)

    print(f"Test: PSNR {summary['psnr']:.2f} dB, SSIM {summary['ssim']:.4f}, MAE {summary['mae']:.2f}, "
          f"colorfulness {summary['colorfulness']:.1f} (real photos {summary['colorfulness_true']:.1f})")
    print(f"Saved metrics.json, per_image.csv and figures to {out_dir}")


def benchmark_colorization(args, cfg):
    """Gray baseline and Zhang et al. (ECCV16, SIGGRAPH17) on our test set, with our metrics.
    Our own models' numbers come from `analyze` (same test images, same metric code)."""
    device = get_device()
    _, _, test_loader = build_color_dataloaders(cfg)
    methods = {"grayscale_baseline": gray_colorize}
    for name in ["eccv16", "siggraph17"]:
        methods["zhang_" + name] = zhang_colorize(load_zhang(name).to(device))

    results = {}
    with start_run(cfg, "benchmark_colorization"):
        for name, colorize in methods.items():
            print(f"Evaluating {name} on {len(test_loader.dataset)} test images...")
            results[name], _ = evaluate_colorizer(colorize, test_loader, device)
            log_metrics({f"{name}/{metric}": value for metric, value in results[name].items()})

    path = os.path.join(cfg["output_dir"], "benchmark", "colorization.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    for name, m in results.items():
        print(f"{name:<20} PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.4f}  MAE {m['mae']:.2f}  "
              f"colorfulness {m['colorfulness']:.1f} (real photos {m['colorfulness_true']:.1f})")
    print(f"Saved to {path}")


def tune_classification(args, cfg):
    search = grid_search if args.method == "grid" else random_search
    trials = search(cfg)

    best = max(trials, key=lambda t: t["best_val_acc"])
    total_time = sum(t["time_sec"] for t in trials)
    print(f"\n{args.method} search results:")
    for t in trials:
        print(f"  lr {t['lr']:.2e}  weight decay {t['weight_decay']:.2e}  "
              f"val acc {t['best_val_acc']:.3f}  ({t['time_sec'] / 60:.1f} min)")
    print(f"Best: lr {best['lr']:.2e}, weight decay {best['weight_decay']:.2e}, val acc {best['best_val_acc']:.3f}")
    print(f"{len(trials)} trials in {total_time / 60:.1f} min")

    # Saved so the grid vs random table can be made from it.
    path = os.path.join(cfg["output_dir"], "tuning", args.method + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"method": args.method, "trials": trials, "best": best, "total_time_sec": total_time}, f, indent=1)
    print(f"Saved to {path}")


def predict_classification(args, cfg):
    device = get_device()
    # The model and its own config (encoder, normalization) come from the checkpoint.
    model, model_cfg = load_checkpoint(args.checkpoint, device)
    class_names = load_class_names(cfg)

    # Same preprocessing as val/test: resize 256, center crop 224, normalize.
    image = get_eval_transforms(model_cfg)(Image.open(args.image).convert("RGB")).to(device)

    if args.gradcam:
        gradcam = GradCAM(model)
        cam, _, probs = gradcam(image)  # Grad-CAM also gives the probabilities
        gradcam.remove()
    else:
        with torch.no_grad():
            probs = model(image.unsqueeze(0)).softmax(dim=1)[0].cpu()

    top_probs, top_classes = probs.topk(5)
    print(f"Top 5 for {args.image}:")
    for rank, (p, c) in enumerate(zip(top_probs.tolist(), top_classes.tolist()), start=1):
        print(f"  {rank}. {class_names[c]:<35} {p:6.1%}")

    if args.gradcam:
        # Named after the image and the checkpoint, so two models don't overwrite each other.
        image_name = file_stem(args.image)
        model_name = file_stem(args.checkpoint)
        path = os.path.join(cfg["output_dir"], "predictions", f"{image_name}_{model_name}.png")
        shown = denormalize(image.cpu(), *get_mean_std(model_cfg))
        title = f"{model_name}: {class_names[top_classes[0]]} ({top_probs[0]:.0%})"
        save_gradcam_figure(shown, cam, title, path)
        print(f"Saved Grad-CAM to {path}")


def predict_colorization(args, cfg):
    """Colorize one photo: it is converted to gray (its L channel), colorized, and saved as
    gray | colorized | original. For a photo that is already black and white, gray | colorized."""
    device = get_device()
    model, model_cfg = load_colorizer(args.checkpoint, device)

    # Resize only (no crop): the U-Net works at any size, so the whole photo is kept.
    image = T.Resize(model_cfg["data"]["augment"]["eval_resize"])(Image.open(args.image).convert("RGB"))
    lab = rgb_to_lab(image)                                          # [H, W, 3]
    L = torch.from_numpy(lab[..., :1]).permute(2, 0, 1) / 100       # [1, H, W] in [0, 1], like the dataset
    with torch.no_grad():
        pred = model(L.unsqueeze(0).to(device))[0].float().cpu()

    gray = to_rgb(L, gray_colorize(L.unsqueeze(0))[0])              # the input as the model sees it
    colorized = to_rgb(L, pred)
    panels = [(gray, "gray input"), (colorized, "colorized")]
    already_gray = np.abs(lab[..., 1:]).max() < 2                   # no real color to compare with
    if not already_gray:
        panels.append((np.asarray(image) / 255, "original"))

    out_dir = os.path.join(cfg["output_dir"], "predictions")
    name = f"{file_stem(args.image)}_{file_stem(args.checkpoint)}"
    save_image_grid(panels, os.path.join(out_dir, name + ".png"), columns=len(panels))
    Image.fromarray((np.clip(colorized, 0, 1) * 255).round().astype(np.uint8)).save(
        os.path.join(out_dir, name + "_colorized.png"))
    print(f"Saved {name}.png (comparison) and {name}_colorized.png to {out_dir}")


def analyze_classification(args, cfg):
    """Error analysis of one checkpoint on the test set:
    the most confused species pairs, and Grad-CAM on correct and wrong predictions.
    With --compare, the same images are also explained by a second model."""

    device = get_device()
    model, model_cfg = load_checkpoint(args.checkpoint, device)
    class_names = load_class_names(cfg)
    model_name = file_stem(args.checkpoint)
    out_dir = os.path.join(cfg["output_dir"], "analysis", model_name)

    # The checkpoint's own config, so the test images get the normalization this model was trained with.
    _, _, test_loader = build_dataloaders(model_cfg)
    test_set = test_loader.dataset
    print(f"Evaluating {model_name} on {len(test_set)} test images...")
    results = evaluate(model, test_loader, device, len(class_names))
    pairs = most_confused_pairs(results["confusion_matrix"], class_names, k=5)

    print(f"Test accuracy {results['accuracy']:.3f}, macro F1 {results['macro_f1']:.3f}")
    print("Most confused species pairs (mistakes in both directions):")
    for p in pairs:
        print(f"  {p['species_a']} <-> {p['species_b']}: {p['total']} "
              f"({p['a_predicted_as_b']} + {p['b_predicted_as_a']})")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "confused_pairs.json"), "w", encoding="utf-8") as f:
        json.dump({"accuracy": results["accuracy"], "macro_f1": results["macro_f1"], "pairs": pairs}, f, indent=1)

    # Pick random correct and wrong test images. The fixed seed gives the same images every run.
    rng = np.random.default_rng(cfg["seed"])
    is_correct = results["predictions"] == results["labels"]
    examples = {
        "correct": rng.choice(np.flatnonzero(is_correct), args.n_examples, replace=False),
        "wrong": rng.choice(np.flatnonzero(~is_correct), args.n_examples, replace=False),
    }

    mean_std = get_mean_std(model_cfg)
    gradcam = GradCAM(model)
    for kind, indices in examples.items():
        panels = []
        for i in indices:
            image, label = test_set[i]
            cam, pred, probs = gradcam(image.to(device))
            if kind == "correct":
                title = f"{class_names[label]} ({probs[pred]:.0%})"
            else:
                title = f"true: {class_names[label]}\npred: {class_names[pred]} ({probs[pred]:.0%})"
            panels.append((overlay(denormalize(image, *mean_std), cam), title))
        save_image_grid(panels, os.path.join(out_dir, f"gradcam_{kind}.png"))
    gradcam.remove()

    if args.compare:
        # Half correct and half wrong examples (for the first model). Each row:
        # input | first model's Grad-CAM | second model's Grad-CAM.
        compare_model(model, model_cfg, model_name, args.compare, test_set, class_names,
                      list(examples["correct"][:3]) + list(examples["wrong"][:3]), out_dir, device)

    with start_run(model_cfg, "analyze_" + model_name):
        log_metrics({"test/accuracy": results["accuracy"], "test/macro_f1": results["macro_f1"]})
        log_folder(out_dir)
    print(f"Saved confused_pairs.json and Grad-CAM figures to {out_dir}")


def compare_model(model, model_cfg, model_name, other_path, test_set, class_names, indices, out_dir, device):
    """Grad-CAM of two models on the same test images, side by side."""
    other, other_cfg = load_checkpoint(other_path, device)
    other_name = file_stem(other_path)
    # The two models may normalize differently (CUB vs ImageNet), so each gets its own transforms.
    other_set = CUBDataset(test_set.hf_data, test_set.indices, get_eval_transforms(other_cfg))

    gradcam, other_gradcam = GradCAM(model), GradCAM(other)
    panels = []
    for i in indices:
        image, label = test_set[i]
        other_image, _ = other_set[i]
        cam, pred, probs = gradcam(image.to(device))
        other_cam, other_pred, other_probs = other_gradcam(other_image.to(device))

        shown = denormalize(image, *get_mean_std(model_cfg))
        other_shown = denormalize(other_image, *get_mean_std(other_cfg))
        panels += [
            (shown.permute(1, 2, 0).numpy(), f"true: {class_names[label]}"),
            (overlay(shown, cam), f"{model_name}:\n{class_names[pred]} ({probs[pred]:.0%})"),
            (overlay(other_shown, other_cam), f"{other_name}:\n{class_names[other_pred]} ({other_probs[other_pred]:.0%})"),
        ]
    gradcam.remove()
    other_gradcam.remove()
    save_image_grid(panels, os.path.join(out_dir, f"compare_{other_name}.png"), columns=3)


def load_class_names(cfg):
    """The 200 species names; position i is the name of label i."""
    with open(cfg["data"]["class_names_path"], encoding="utf-8") as f:
        return json.load(f)


def file_stem(path):
    """'outputs/checkpoints/best.pt' -> 'best'"""
    return os.path.splitext(os.path.basename(path))[0]


def train_captioning(args, cfg):
    """Train a caption decoder on cached features of the frozen encoder (computed first if missing)."""
    if not cfg["model"].get("freeze_encoder", True):
        raise ValueError("Captioning trains on cached features, so model.freeze_encoder must be true.")
    run_name = file_stem(args.config)
    vocab = Vocabulary.load(cfg["captions"]["vocab_path"])

    train_loader, val_loader = build_caption_loaders(cfg, vocab)   # runs the encoder once if the cache is missing
    model = build_captioner(cfg, len(vocab))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['model']['decoder']}: {n_params / 1e6:.2f}M parameters, vocabulary {len(vocab)} words, "
          f"{len(train_loader.dataset)} train images, {len(val_loader.dataset)} val captions")

    train_cfg = cfg["train"]
    task = CaptioningTask(vocab, cfg["captions"]["max_len"],
                          label_smoothing=train_cfg.get("label_smoothing", 0.1),
                          grad_clip=train_cfg.get("grad_clip", 5.0),
                          monitor=train_cfg.get("monitor", "loss"))     # "loss" or "bleu4"

    with start_run(cfg, run_name):
        history, checkpoint_path = train_model(model, train_loader, val_loader, cfg, run_name, task=task)

        # "acc" in the curves is the share of words predicted correctly (teacher forcing).
        curves_path = os.path.join(cfg["output_dir"], "figures", "curves", run_name + ".png")
        plot_training_curves(history, curves_path)
        log_file(curves_path)
        log_file(checkpoint_path)

        best_loss = min(history["val_loss"])
        log_metrics({"best_val_loss": best_loss, "best_val_perplexity": float(np.exp(best_loss))})
        print(f"Best val loss {best_loss:.3f} (perplexity {np.exp(best_loss):.1f}). Checkpoint: {checkpoint_path}")


def decoding_name(beam_size):
    """1 -> 'greedy', 3 -> 'beam3' (column and metric names)."""
    return "greedy" if beam_size == 1 else f"beam{beam_size}"


def crop_for_display(cfg):
    """Resize + center crop like get_eval_transforms, without normalizing: the picture the encoder saw,
    so the 7x7 attention regions line up with it."""
    return T.Compose([T.Resize(cfg["data"]["augment"]["eval_resize"]), T.CenterCrop(cfg["data"]["image_size"])])


def predict_captioning(args, cfg):
    """Caption one photo. Needs the decoder checkpoint, the Milestone 1 encoder checkpoint it was trained
    on (model.encoder_checkpoint in its config) and configs/vocab.json; not the dataset."""
    device = get_device()
    model, model_cfg = load_captioner(args.checkpoint, device)
    vocab = Vocabulary.load(model_cfg["captions"]["vocab_path"])
    encoder, transform = load_frozen_encoder(model_cfg, device)

    image = Image.open(args.image).convert("RGB")
    with torch.no_grad():
        features = encode_regions(encoder, transform(image).unsqueeze(0).to(device))   # [1, 49, C]
    method = "beam" if args.beam > 1 else "greedy"
    [caption], [attention] = generate_captions(model, features, vocab, model_cfg["captions"]["max_len"], device,
                                               method, args.beam, return_attention=True)
    print(f"{args.image} ({decoding_name(args.beam)}): {caption}")

    if args.attention:
        if attention is None:
            print("No attention figure: only the LSTM decoder has one attention map per word.")
            return
        shown = np.asarray(crop_for_display(model_cfg)(image)) / 255
        path = os.path.join(cfg["output_dir"], "predictions",
                            f"{file_stem(args.image)}_{file_stem(args.checkpoint)}_attention.png")
        save_attention_figure(shown, caption, attention, path)
        print(f"Saved the attention maps to {path}")


def analyze_captioning(args, cfg):
    """Test-set evaluation of one caption decoder with greedy decoding and beam search (3, 5 and --beam):
    BLEU-1..4, METEOR, ROUGE-L, CIDEr, vocabulary used, copies of train captions; a table with every
    caption, and figures (examples, best and worst by CIDEr, attention maps for the LSTM)."""
    device = get_device()
    model, model_cfg = load_captioner(args.checkpoint, device)
    vocab = Vocabulary.load(model_cfg["captions"]["vocab_path"])
    max_len = model_cfg["captions"]["max_len"]
    model_name = file_stem(args.checkpoint)
    out_dir = os.path.join(cfg["output_dir"], "analysis", model_name)
    os.makedirs(out_dir, exist_ok=True)
    class_names = load_class_names(cfg)

    # The checkpoint's own config: the features of the encoder this decoder was trained on.
    ensure_features(model_cfg)
    test = load_features(model_cfg, "test")
    train_captions = [c for captions in load_features(model_cfg, "train")["captions"] for c in captions]
    n = min(args.limit or len(test["features"]), len(test["features"]))
    features, references = test["features"][:n], test["captions"][:n]
    hf_test = load_cub("test", model_cfg)                 # same order as the cached test features
    table = pd.DataFrame({"species": [class_names[c] for c in list(hf_test["label"])[:n]],
                          "reference": [refs[0] for refs in references]})

    results = {}
    for beam_size in sorted({1, 3, 5, args.beam}):
        name = decoding_name(beam_size)
        print(f"{model_name}: {name} on {n} test images...")
        start = time.time()
        generated = generate_captions(model, features, vocab, max_len, device,
                                      "beam" if beam_size > 1 else "greedy", beam_size)
        minutes = (time.time() - start) / 60
        summary, per_image = score_captions(generated, references, train_captions)
        results[name] = {**summary, "generate_minutes": minutes}
        table[name] = generated
        table[name + "_cider"] = per_image["cider"]
        print("  " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in summary.items() if v is not None))

    table.to_csv(os.path.join(out_dir, "captions.csv"), index_label="test_index")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    report = {"model": model_name, "test_images": n, "test": results, "best_epoch": checkpoint["epoch"],
              "val_loss": checkpoint["val_loss"], "val_bleu4": checkpoint.get("val_bleu4"),
              "params_millions": sum(p.numel() for p in model.parameters()) / 1e6}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)

    # Figures, with the decoding chosen by --beam (and greedy next to it).
    shown = decoding_name(args.beam)
    names = ["greedy"] if shown == "greedy" else ["greedy", shown]
    crop = crop_for_display(model_cfg)

    def example_rows(indices):
        images = [np.asarray(crop(hf_test[int(i)]["image"].convert("RGB"))) / 255 for i in indices]
        rows = [{"label": table.species[i],
                 "generated": [(m, table[m][i], f"CIDEr {table[m + '_cider'][i]:.2f}") for m in names],
                 "references": references[i][:3]} for i in indices]
        return images, rows

    samples = np.linspace(0, n - 1, min(args.n_examples, n)).astype(int)     # spread over the species
    order = table[shown + "_cider"].sort_values().index                       # lowest CIDEr first
    k = min(args.n_examples, n)
    for kind, indices in [("samples", samples), ("best", list(order[::-1][:k])), ("worst", list(order[:k]))]:
        save_caption_examples(*example_rows(indices), os.path.join(out_dir, f"captions_{kind}.png"),
                              title=f"{model_name}, {shown}: {kind}")

    # Attention maps (LSTM only): two of the best and two of the worst captions.
    if model_cfg["model"]["decoder"] == "lstm_attention":
        picks = list(order[::-1][:2]) + list(order[:2])
        captions, attentions = generate_captions(model, features[picks], vocab, max_len, device,
                                                 "beam" if args.beam > 1 else "greedy", args.beam,
                                                 return_attention=True)
        for rank, (i, caption, attention) in enumerate(zip(picks, captions, attentions)):
            kind = "best" if rank < 2 else "worst"
            image = np.asarray(crop(hf_test[int(i)]["image"].convert("RGB"))) / 255
            save_attention_figure(image, caption, attention,
                                  os.path.join(out_dir, f"attention_{kind}_{rank % 2 + 1}.png"),
                                  title=f"{table.species[i]}: {caption}")

    with start_run(model_cfg, "analyze_" + model_name):
        log_metrics({f"test/{name}/{metric}": value for name, summary in results.items()
                     for metric, value in summary.items() if value is not None})
        log_folder(out_dir)

    print_caption_table(results)
    print(f"Saved metrics.json, captions.csv and figures to {out_dir}")


def benchmark_captioning(args, cfg):
    """BLIP-base, zero-shot, on the same test images (same center crop) with the same metrics.
    Our own models' numbers come from `analyze` (same references, same metric code)."""
    device = get_device()
    hf_test = load_cub("test", cfg)
    n = min(args.limit or len(hf_test), len(hf_test))
    references = [clean_captions(d) for d in list(hf_test["description"])[:n]]   # what the feature cache stores
    hf_train, train_indices = get_split(cfg, "train")
    descriptions = hf_train["description"]
    train_captions = [c for i in train_indices for c in clean_captions(descriptions[i])]

    model, processor = load_blip(device)
    crop = crop_for_display(cfg)
    generated = []
    start = time.time()
    batch_size = 32
    for first in range(0, n, batch_size):
        images = [crop(hf_test[i]["image"].convert("RGB")) for i in range(first, min(first + batch_size, n))]
        generated += blip_captions(model, processor, images, device, beam_size=args.beam)
        print(f"  BLIP: {len(generated)}/{n} images", end="\r")
    minutes = (time.time() - start) / 60

    summary, per_image = score_captions(generated, references, train_captions)
    results = {f"blip_base_{decoding_name(args.beam)}": {**summary, "generate_minutes": minutes}}
    out_dir = os.path.join(cfg["output_dir"], "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "captioning.json"), "w", encoding="utf-8") as f:
        json.dump({"test_images": n, "results": results}, f, indent=1)
    pd.DataFrame({"blip": generated, "cider": per_image["cider"], "reference": [r[0] for r in references]}
                 ).to_csv(os.path.join(out_dir, "captioning_blip.csv"), index_label="test_index")

    with start_run(cfg, "benchmark_captioning"):
        log_metrics({f"{name}/{metric}": value for name, summary in results.items()
                     for metric, value in summary.items() if value is not None})
        log_folder(out_dir)
    print_caption_table(results)
    print(f"Saved captioning.json and captioning_blip.csv to {out_dir}")


def print_caption_table(results):
    """One line per decoding method (or model), in the order of the report tables."""
    print(f"{'':<16}" + "".join(f"{m:>9}" for m in METRICS + ["vocab", "copied"]))
    for name, s in results.items():
        values = [s[m] for m in METRICS] + [s["vocab_used"], s.get("copied")]
        print(f"{name:<16}" + "".join(f"{'-':>9}" if v is None else f"{v:>9.3f}" if isinstance(v, float)
                                      else f"{v:>9}" for v in values))


def not_implemented(args, cfg):
    print(f"'{args.command}' for '{args.task}' is not implemented yet (Milestone 2).")


# Task registry: for each task, which function runs each command.
# Milestone 2 steps only add their functions here; main() below never changes.
TASKS = {
    "classification": {"train": train_classification, "tune": tune_classification,
                       "predict": predict_classification, "analyze": analyze_classification},
    "colorization": {"train": train_colorization, "analyze": analyze_colorization,
                     "predict": predict_colorization, "benchmark": benchmark_colorization},
    "captioning": {"train": train_captioning, "predict": predict_captioning,
                   "analyze": analyze_captioning, "benchmark": benchmark_captioning},
}
# Short names that mean the same task (the brief's example uses --task caption).
ALIASES = {"caption": "captioning"}


def main():
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="Plumage: CUB-200 bird project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eda = subparsers.add_parser("eda", help="data analysis, saves figures to outputs/figures/eda/")
    train = subparsers.add_parser("train", help="train a model")
    tune = subparsers.add_parser("tune", help="hyperparameter search")
    predict = subparsers.add_parser("predict", help="run a trained model on one image")
    analyze = subparsers.add_parser("analyze", help="test-set evaluation with figures")
    benchmark = subparsers.add_parser("benchmark", help="compare with open-source models on the test set")

    # Arguments every command has
    for sub in [eda, train, tune, predict, analyze, benchmark]:
        sub.add_argument("--task", default="classification", choices=list(TASKS) + list(ALIASES))
        sub.add_argument("--config", default="configs/base.yaml", help="path to a YAML config")

    tune.add_argument("--method", choices=["grid", "random"], default="grid")
    predict.add_argument("--image", required=True, help="path to an image")
    predict.add_argument("--checkpoint", required=True, help="path to a saved model (.pt)")
    predict.add_argument("--gradcam", action="store_true", help="also save a Grad-CAM heatmap")
    predict.add_argument("--attention", action="store_true", help="captioning: also save the attention maps (LSTM)")
    for sub in [predict, analyze, benchmark]:
        sub.add_argument("--beam", type=int, default=3, help="captioning: beam size (1 = greedy decoding)")
    analyze.add_argument("--checkpoint", required=True, help="path to a saved model (.pt)")
    analyze.add_argument("--compare", help="a second checkpoint shown on the same images "
                         "(classification: Grad-CAM; colorization: side-by-side colors)")
    analyze.add_argument("--n-examples", type=int, default=6, help="how many correct and how many wrong images to show")
    for sub in [analyze, benchmark]:
        sub.add_argument("--limit", type=int, help="captioning: only the first N test images (quick check)")

    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    if args.command == "eda":
        eda_command(args, cfg)
        return
    args.task = ALIASES.get(args.task, args.task)   # "caption" -> "captioning"
    command = TASKS[args.task].get(args.command, not_implemented)
    command(args, cfg)


if __name__ == "__main__":
    main()
