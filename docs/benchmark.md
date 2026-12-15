# Benchmark: our classifiers vs published ResNet-50 results on CUB-200-2011

We compare against **published numbers** (option 2 of section 5.11 of the brief) rather than re-running other people's code.

## Is the comparison fair?

| | Ours | Published papers below |
|---|---|---|
| Test set | Official CUB test split, 5,794 images (`Multimodal-Fatima/CUB_test`) | Same official split |
| Metric | Top-1 accuracy on the test set | Same |
| Labels used | Image + species label only | Same (no boxes or parts) |
| Backbone | ResNet-50 pretrained on ImageNet, fine-tuned | Same |
| Training images | 5,389 (600 kept for val, 5 duplicates removed) | All 5,994 |
| Input size | 224×224 | 224 or 448 (see the table) |

The test split, the metric and the backbone are the same, so the numbers can be compared. The differences are in the training recipe, and they are explained below.

## Results

| Model | Input | Epochs | Test accuracy | Source |
|---|---|---|---|---|
| Scratch CNN (ours) | 224 | 40 | 40.2% | Step 3 |
| ResNet-50 frozen (ours) | 224 | 15 | 64.3% | Step 4 |
| **ResNet-50 fine-tuned (ours, final)** | **224** | **20** | **82.9%** | Step 4 |
| ResNet-50 fine-tuned | 224 | 90 | 81.5% | Li et al., *Dynamic Computational Time for Visual Attention* (DT-RAM), 2017, Table 5 |
| ResNet-50 fine-tuned | 448 | 90 | 84.5% | Same paper, Tables 3 and 5; also used as the baseline in NTS-Net (Yang et al., ECCV 2018) |
| ResNet-50 fine-tuned | 448 | 95 | 85.3% (±0.2) | Xie et al., *Cut-Thumbnail*, ACM MM 2021, Table 6 |
| NTS-Net (ResNet-50 + learned part zooming) | 448 | – | 87.5% | Yang et al., *Learning to Navigate for Fine-grained Classification*, ECCV 2018 |

Links (the full citations are in [references.md](references.md)):
- DT-RAM: https://arxiv.org/abs/1703.10332
- NTS-Net: https://arxiv.org/abs/1809.00287 (ECCV: https://openaccess.thecvf.com/content_ECCV_2018/html/Ze_Yang_Learning_to_Navigate_ECCV_2018_paper.html)
- Cut-Thumbnail: https://arxiv.org/abs/2103.05342

## Where the differences come from

1. **Input size matters most.** At the **same 224 px size**, our 82.9% is slightly above the published 81.5%. The papers that report 84.5–85.3% use 448 px. The DT-RAM paper measured the effect directly: the same ResNet-50 goes from 81.5% at 224 to 84.5% at 448, a gain of 3 points from the image size alone. Species are often separated by small details like wing bars, eye rings and bill shape, which only cover a few pixels at 224.
2. **Better ImageNet weights.** We use torchvision's `IMAGENET1K_V2` weights (80.9% ImageNet accuracy). Papers from 2017–2018 used the original ResNet-50 weights (about 76% on ImageNet). A stronger starting point probably explains why we beat the 224 px number with 20 epochs instead of 90.
3. **Less training data.** We train on 5,389 images, because 600 are kept for validation and 5 duplicates were removed. The papers train on all 5,994 (10% more) and usually don't keep a separate validation set.
4. **Shorter schedule.** We use 20 epochs with AdamW and a cosine schedule. The papers use 90–95 epochs with SGD and step decay. Our val curve had flattened by epoch 16, so more epochs at 224 probably wouldn't add much.
5. **No fine-grained tricks.** NTS-Net adds a module that finds and zooms into informative parts, which gains another 3 points over its own ResNet-50 baseline. We only use the whole image.
6. **Noise.** With 5,794 test images, the 95% confidence interval on our accuracy is about ±1 point. So the 1.4-point gap to the 224 px paper is small and not a big win.

**In short:** at the same input size we match the published ResNet-50 result. The 2–3 point gap to the 448 px results is about what the DT-RAM paper attributes to resolution alone. Training at 448 px is the first thing we would try next, at about 4× the compute per image.

---

# Benchmark: our colorizers vs Zhang et al. on CUB-200-2011

There are no published colorization results on CUB, so we use option 1 of section 5.11: we **run open-source models ourselves** on our test set and score them with our metrics (`python -m src.cli benchmark --task colorization`).

- **ECCV16:** Zhang, Isola & Efros, *Colorful Image Colorization*, ECCV 2016. Predicts a probability for each of 313 ab color bins and re-weights rare, saturated colors during training.
- **SIGGRAPH17:** Zhang et al., *Real-Time User-Guided Image Colorization with Learned Deep Priors*, SIGGRAPH 2017, used with no user hints. A U-Net with a regression loss, closer to our model.

Code and weights: https://github.com/richzhang/colorization (BSD-2 licence).

## Is the comparison fair?

| | Ours | Zhang et al. |
|---|---|---|
| Test images | Official CUB test split, 5,794 images, resized to 256 and center-cropped to 224 | **Same images, same crop** |
| Input | L channel (Lab) | Same L, resized to 256 (their training size); their ab is resized back to 224 |
| Metrics | PSNR, SSIM, MAE, colorfulness on RGB (`src/evaluation/color_metrics.py`) | **Same code** (`evaluate_colorizer`) |
| Training data | 5,389 CUB train images | 1.3M ImageNet images (never saw CUB) |

The images, the crop and the metric code are identical. The only adaptation is the 224 → 256 → 224 resize for their models, which is also what their own demo does (predict at 256, resize the colors to the photo).

## Results

| Model | Training data | Test PSNR (dB) | SSIM | MAE | Colorfulness |
|---|---|---|---|---|---|
| Real photos | – | – | – | – | 38.5 |
| Grayscale baseline | – | 22.60 | 0.924 | 14.91 | 0.0 |
| Zhang et al. ECCV16 | ImageNet, 1.3M | 21.85 | 0.915 | 15.02 | **39.6** |
| Zhang et al. SIGGRAPH17 | ImageNet, 1.3M | 23.62 | 0.925 | 12.35 | 29.4 |
| ResNet-50 U-Net, L1 (ours) | CUB, 5.4k | **24.40** | **0.930** | **11.34** | 24.5 |
| Scratch-CNN U-Net (ours) | CUB, 5.4k | 23.63 | 0.926 | 12.59 | 18.1 |
| **ResNet-50 U-Net, color bins (ours, final)** | CUB, 5.4k | 22.66 | 0.919 | 13.46 | **38.9** |

SSIM and PSNR on images in [0, 1]; MAE on the 0–255 scale; colorfulness: Hasler & Süsstrunk (2003), closer to the real photos is better.

## Where the differences come from

**Ours scores best on all three pixel metrics; ECCV16 is the only one as colorful as the real photos, and it scores below the gray baseline.** Even our scratch-CNN U-Net matches SIGGRAPH17 on PSNR. Our final color-bins model is as vivid as ECCV16 (38.9 vs 39.6) and 0.8 dB higher on PSNR. Three reasons:
1. **Loss.** ECCV16 classifies into color bins and boosts rare, saturated colors, so its colors are as vivid as the real photos (39.6 vs 38.5), but a confident wrong color costs more PSNR than a dull one: it ends 0.75 dB **below** the gray baseline. Our L1 regression plays safe: the highest PSNR, but only 64% of the real colorfulness. SIGGRAPH17 also uses a regression loss and lands in between on both. On a sample of 32 test images (all albatrosses), ECCV16 painted grey albatrosses orange-brown.
2. **Data.** They trained on 1.3M varied photos; we trained on 5.4k bird photos. Ours knows birds and their backgrounds (water, sky, branches); theirs knows far more objects.
3. **Domain.** Our decoder was trained only on CUB, so its "safe" colors are the typical colors of birds and their backgrounds; theirs never saw CUB. The encoder's Milestone 1 fine-tuning is not the reason: our experiment with the plain ImageNet encoder scored the same (24.33 dB, report notes Step 3).

**What this means.** PSNR, SSIM and MAE reward the safest colors, and colorfulness rewards the boldest; they rank ours, SIGGRAPH17 and ECCV16 in opposite orders. Our L1 model is the most *accurate* on birds, not the most *vivid*. Judging which one looks more natural would need people to compare them, as Zhang et al. did with their colorization "Turing test".

**Our color-bins experiment confirms the loss is the cause.** The same U-Net retrained with ECCV16's loss (color bins, rare colors weighted up) reaches colorfulness 38.9, as vivid as the real photos and as ECCV16, and drops to 22.66 dB, between ECCV16 and SIGGRAPH17. With the same architecture and data, the loss alone moves a model from one end of the trade-off to the other (details in the report notes, Step 3).

---

# Benchmark: our captioner vs BLIP and published results on CUB-200-2011

We use both options of section 5.11: we **run an open-source captioner ourselves** on our test set (`python -m src.cli benchmark --task caption`), and we cite the published CUB captioning scores we found.

- **BLIP-base:** Li et al., *BLIP: Bootstrapping Language-Image Pre-training*, ICML 2022 (`Salesforce/blip-image-captioning-base`). A general captioner pretrained on image–text pairs from the web and fine-tuned on COCO captions. We use it zero-shot: no training on CUB.
- **Hendricks et al.**, *Generating Visual Explanations*, ECCV 2016. An LSTM trained on CUB captions. Their "Description" model is the plain captioner, like ours; their full model is also told the species and is trained to mention what makes it different.

## BLIP: is the comparison fair?

| | Ours | BLIP-base |
|---|---|---|
| Test images | Official CUB test split, 5,794 images, resized to 256 and center-cropped to 224 | **Same images, same crop** (resized to BLIP's own input size) |
| Decoding | Beam 3, at most 25 words | Beam 3, about the same limit |
| Metrics | `score_captions`: all 10 references, same word splitting | **Same code** |
| Training data | 5,389 CUB images with 10 captions each | Web image–text pairs, then COCO captions; never CUB |

The images and the scoring are identical. The **style** is not: BLIP never saw how CUB captions are written, and these metrics compare words. So this measures "who writes like a CUB annotator", which favors us.

## Results: BLIP

| Model | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Words used | Different captions |
|---|---|---|---|---|---|---|---|
| BLIP-base, zero-shot | 0.444 | 0.078 | 0.133 | 0.326 | 0.037 | **319** | **1,439** |
| One fixed sentence for every image | 0.874 | 0.576 | 0.344 | 0.706 | 0.400 | 11 | 1 |
| LSTM + attention, greedy (ours) | 0.919 | 0.532 | 0.325 | 0.638 | 0.505 | 61 | 857 |
| Transformer, beam 3 (ours) | 0.917 | **0.679** | 0.400 | 0.753 | 0.780 | 31 | 80 |
| **LSTM + attention, beam 3 (ours, final)** | **0.922** | 0.677 | **0.402** | **0.754** | **0.801** | 45 | 117 |

The fixed sentence is "this bird has wings that are brown and has a white belly".

1. **Different task.** BLIP describes the scene: its most common caption is "a small bird perched on a branch of a tree" (718 images). The CUB captions describe the bird itself: wings, belly, bill, colors. So a BLIP caption can be right about the photo and still share few words with the references.
2. **The gap is mostly style, not understanding.** Even one fixed CUB-style sentence beats BLIP on every metric. So these numbers don't show that our model sees better than BLIP; they show that it learned the CUB format.
3. **BLIP is more varied:** 319 words and 1,439 different captions, against 45 and 117 for our final model.

Fine-tuning BLIP on the CUB captions would be the fair way to compare the two models themselves; we didn't have the time for it.

## Results: published scores

| Model | References per image | METEOR | CIDEr |
|---|---|---|---|
| Hendricks et al., "Description" (Table 1) | 5 | 27.7 | 42.0 |
| Hendricks et al., full "Explanation" model (Table 1) | 5 | 29.2 | 56.7 |
| LSTM + attention, greedy (ours) | first 5 | 27.6 | 44.1 |
| LSTM + attention, beam 3 (ours, final) | first 5 | 22.6 | 21.9 |
| LSTM + attention, beam 3 (ours, final) | all 10 | 40.2 | 80.1 |

Ours are multiplied by 100 here, which we assume is also the scale of the paper.

**Only the rows with 5 references can be compared, and only roughly.** The paper reports 5 sentences per image, our dataset has 10, and more references always make a match easier. We scored our captions against the first 5, but we don't know whether those are the same 5. Their image features are also stronger (a compact bilinear network with 84% accuracy on CUB, ours 82.9%), and the paper doesn't say which metric code it uses.

- Our **greedy** LSTM is at about the level of their plain description model.
- Our **final** model (beam 3) is clearly below it with these 5 references. It wins only when the more repetitive references 6–10 are included (explained in the report notes, Step 5).

**In short:** with all 10 references our captioner is far ahead of zero-shot BLIP, mainly because it learned the CUB style. Against the published CUB captioner, our greedy captions are about equal, and beam search trades detail for safe, common sentences.

Links: BLIP https://arxiv.org/abs/2201.12086, Hendricks et al. https://arxiv.org/abs/1603.08507
