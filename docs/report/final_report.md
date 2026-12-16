<div class="title" markdown="1">

<p class="name">From Pixels to Language:<br>Bird Classification, Colorization and Captioning on CUB-200-2011</p>
<p class="sub">CSE485/488 Deep Learning – Final Project Report (Milestones 1 and 2)<br>Team 03 – Plumage</p>

| | |
|---|---|
| Jana Hany Elshafie | 22P0235 |
| Habeba Adel Sallam | 22P0259 |
| Nouran Mokhtar Elsayed | 22P0254 |
| Mohamed Yehia Zakaria | 22P0064 |
| Abdallah Belal Momen | 22P0036 |

<p>December 2026</p>

<div class="abstract" markdown="1">

**Abstract.** In this project we used one bird dataset, CUB-200-2011, for three tasks: naming the species, coloring a gray photo, and writing a caption. We started with a CNN trained from scratch (40.2% test accuracy) and then fine-tuned a pretrained ResNet-50 (82.9%), which is close to published results at the same image size. For colorization we built U-Nets around our encoders. With an L1 loss we got the best pixel scores (24.40 dB PSNR) but dull colors. With a color-bin loss the colors became as vivid as the real photos, but the PSNR dropped to 22.66 dB. For captioning we trained an LSTM with attention and a Transformer on frozen ResNet-50 features. The LSTM with beam search got a CIDEr of 0.801, but we also show that a big part of this score comes from repeating a common sentence template. We report what worked, what did not, and why we think so.

</div>
</div>

<!-- contents -->

# Introduction

## The problem

The goal of the project is to go "from pixels to language": take an image, understand it, and in the end describe it in words. We did this with three tasks on the same images:

1. **Classification:** which of 200 bird species is in the photo?
2. **Colorization:** given only the gray version of the photo, what were the colors?
3. **Captioning:** write one sentence that describes the bird.

The idea that connects them is the **encoder**, the part of the network that turns an image into features. We trained it in Milestone 1 for classification and then reused it in Milestone 2 for the other two tasks (@fig:overview). For colorization we also tested if this reuse really helps.

!fig[overview] diagram_overview.svg 88 :: The whole system. The encoder is shared, and each task has its own head or decoder.

## The dataset and why we chose it

We chose CUB-200-2011 [@wah], which has 11,788 photos of 200 bird species, together with the captions of Reed et al. [@reed]. We had three reasons:

- **It fits all three tasks.** Every image has a species label and 10 captions written by people, and color really matters for birds.
- **It is small enough for us.** It is about 1.2 GB, so we could train on the free T4 GPUs of Kaggle and Colab.
- **It is a hard problem.** Many species look almost the same and differ only in small details like the wing bars or the shape of the bill. There are only about 30 training images per species, so it is a good place to see how much transfer learning helps.

# Data

We load the dataset from Hugging Face (`Multimodal-Fatima/CUB_train` and `CUB_test`). The numbers and figures in the EDA come from one command, `python -m src.cli eda`.

!fig[samples] eda_sample_grid.png 74 :: Random training images with their species names.

## Splits

The dataset only has a train set (5,994 images) and a test set (5,794 images). If we made our choices by looking at the test accuracy, the final number would be too good to be true. So we took 3 images per species out of train and used them for validation. We split per species because a normal random split could leave some species with no validation image. The chosen images are saved in a file, so the whole team and all three tasks use the same split.

!tab[splits] The splits used for all three tasks.

| Split | Images | Used for |
|---|---|---|
| Train | 5,389 | training (5,994 − 600 validation − 5 duplicates) |
| Validation | 600 | choosing models and settings |
| Test | 5,794 | final evaluation |

## What we found in the EDA

**Class balance.** The train set is almost perfectly balanced (26–27 images per species), but the test set is not (11–30 images, @fig:classdist). So we did not use class weights in training, but we report macro F1 next to accuracy, because it gives every species the same weight.

!fig[classdist] eda_class_distribution.png 66 :: Images per species in the train, validation and test splits.

**Image sizes.** Most images are about 500×375 pixels. Only 148 images have a side smaller than 224, so resizing to 224×224 is fine (@fig:imgstats). We found 8 grayscale images and no broken files. We kept the grayscale ones and converted them to RGB.

!fig[imgstats] eda_image_stats.png 72 :: Image width, height, aspect ratio and file size.

**Duplicates.** We searched for duplicate photos with perceptual hashing (pHash) and got 8 candidate pairs. When we looked at them, 3 were just different birds on a plain sky or snow background. We added a second hash (dHash) as a check: the real duplicates differ by 0–1 bits, and the wrong ones by 15–17. This left 3 train–train pairs and 2 train–test pairs (@fig:dupchan). The train–test pairs are a real problem, because the model would see test photos during training. We removed 5 images from train and did not change the test set.

**Channel statistics.** Our images are a bit greener and bluer than ImageNet, which makes sense with all the trees, sky and water. We use the ImageNet mean and std for pretrained models, because they were trained with them, and the CUB values for our own CNN.

!fig[dupchan] eda_duplicates.png 17 | eda_channel_stats.png 70 :: Left: duplicate pairs found with pHash and dHash. Right: channel mean and std, CUB vs ImageNet.

**Captions.** Every image has exactly 10 captions, with 15.3 words on average, and 95% of them have 24 words or fewer (@fig:capstats). About 100 captions had a broken character in place of every space, and there were many symbols like `/`, `;` and `&`.

!fig[capstats] eda_caption_stats.png 62 | eda_top_words.png 32 :: Caption lengths and the most common words.

## Cleaning and the caption vocabulary

We wrote a `clean_caption()` function that fixes the broken characters, makes everything lowercase and removes odd symbols. This reduced the vocabulary from 6,690 to 4,076 words. Many of the remaining rare words are typos, like "abdomin" and "ablack".

For captioning we built the vocabulary **only from the training captions**, so no words leak from validation or test. Words that appear fewer than 5 times become `<unk>`. This gives 1,191 entries (including 4 special tokens), and only about 1 word in 200 becomes `<unk>`. We cut captions at 25 words, which affects 4.0% of the training captions.

## Preprocessing and augmentation

!tab[aug] Preprocessing for each task. Validation and test images are always resized to 256 and center-cropped to 224, with no randomness.

| Task | Training augmentation | Why |
|---|---|---|
| Classification | random crop (50–100% of the image), horizontal flip, rotation up to 10°, small brightness, contrast and saturation changes (0.2), very small hue change (0.02) | More variety from few images. Hue is kept small because color separates some species, e.g. Summer and Scarlet Tanager. No vertical flips, because birds are not upside down. |
| Colorization | random crop and horizontal flip only | Changing the colors would change the answer we want the model to learn. |
| Captioning | none on the images; one random caption out of 10 each epoch | The encoder is frozen, so we compute its features once and save them. The changing captions give some variety. |

!fig[aug] eda_augmentation_preview.png 100 :: One training image and 8 random augmentations of it (classification).

For colorization we convert the images to the **Lab** color space. L is the lightness, which is exactly the gray photo, and the two channels a and b hold the color. So the model gets L and only has to predict ab. In RGB it would also have to redraw the brightness that we already gave it.

# Models

## Encoders and classifiers

**CNN from scratch.** Our baseline is a simple network with 5 blocks. Each block has two 3×3 convolutions with BatchNorm and ReLU, then max pooling (@tab:scratch). At the end we use global average pooling instead of flattening, so the last layer is 512 → 200 instead of 25,088 → 200. This means far fewer parameters and less overfitting. The total is 4.82M parameters.

!tab[scratch] The scratch CNN for a 224×224 input.

| Block | Channels | Output size |
|---|---|---|
| 1 | 3 → 32 | 112×112 |
| 2 | 32 → 64 | 56×56 |
| 3 | 64 → 128 | 28×28 |
| 4 | 128 → 256 | 14×14 |
| 5 | 256 → 512 | 7×7 |
| average pooling + dropout 0.3 + linear | 512 → 200 | 1×1 |

**ResNet-50.** For transfer learning we used ResNet-50 [@resnet] with the torchvision ImageNet weights (`IMAGENET1K_V2`). We removed its last layer and added our own for 200 species. We tried it in two ways:

- **Frozen:** only the new last layer learns (0.41M of 23.9M parameters).
- **Fine-tuned:** all layers learn, with a small learning rate so that the ImageNet knowledge is adjusted and not destroyed.

## Colorization: U-Net

Our colorizer is a U-Net [@unet] with one of our encoders as its left side (@fig:unet). The 7×7 map at the bottom knows *what* is in the photo but not exactly *where*. The skip connections bring back the fine details, so the colors can follow the outline of the bird. At each of the 5 decoder levels we upsample by 2, join the skip connection, and apply two Conv–BatchNorm–ReLU layers.

!fig[unet] diagram_unet.svg 84 :: The U-Net colorizer. The encoder goes down on the left and the decoder goes up on the right.

We trained four versions (@tab:colormodels). The first three predict the ab values directly with an **L1 loss**. The fourth uses the idea of Zhang et al. [@zhang16]: it treats colorization as **classification over 220 color bins**. Each pixel gets a probability for each bin, rare colors count more in the loss, and the final color is a sharpened average of the probabilities (temperature 0.38).

!tab[colormodels] The four colorization models.

| Model | Encoder starts from | Output and loss | Parameters |
|---|---|---|---|
| Scratch-CNN U-Net | our Milestone 1 scratch CNN | ab, L1 | 7.9M |
| ResNet-50 U-Net (CUB) | our Milestone 1 fine-tuned ResNet-50 | ab, L1 | 32.5M |
| ResNet-50 U-Net (ImageNet) | plain ImageNet ResNet-50 | ab, L1 | 32.5M |
| ResNet-50 U-Net, color bins | plain ImageNet ResNet-50 | 220 color bins, weighted cross-entropy | 32.5M |

We chose L1 and not L2 at the start because a gray feather could be brown, red or blue. When the model is not sure, L2 pushes it to the average of these colors, which is a dull brown. L1 pushes it to the median, which should be a little better. As we show later, this was not enough.

## Captioning: two decoders

The encoder is our fine-tuned ResNet-50 and it stays frozen. It gives 7×7 = 49 regions with 2048 numbers each. Both decoders write the caption one word at a time and can look at any region for each word (@fig:captioner).

!fig[captioner] diagram_captioner.svg 88 :: The captioning model.

- **LSTM with soft attention** (Show, Attend and Tell [@sat]). For every word it calculates a weight for each of the 49 regions, so we can also see where it "looks". 6.73M parameters.
- **Transformer decoder** [@attention]. 3 layers, 8 heads, size 512, with masked self-attention over the words and cross-attention over the regions. 14.92M parameters.

We use two ways to pick the words. **Greedy** takes the most likely word at each step. **Beam search** keeps the 3 or 5 best partial sentences and picks the best one at the end, with length normalization.

# Experiments

## Training setup

All tasks use the same training loop with AdamW [@adamw], a cosine learning rate schedule [@sgdr], mixed precision, early stopping, and a checkpoint of the best validation epoch. We trained on Kaggle and Colab T4 GPUs, because one classification epoch took about 16 minutes on a laptop CPU.

!tab[settings] Training settings. Weight decay is 1e-4 in all these runs.

| Run | Learning rate | Max epochs | Patience | Batch | Best epoch chosen by |
|---|---|---|---|---|---|
| Scratch CNN | 3e-4 | 40 | 10 | 32 | val accuracy |
| ResNet-50 frozen | 1e-3 | 15 | 5 | 32 | val accuracy |
| ResNet-50 fine-tuned | 1e-4 | 20 | 5 | 32 | val accuracy |
| All U-Nets | decoder 3e-4, encoder 3e-5 | 5 + 15 | 5 | 32 | val loss |
| LSTM + attention | 4e-4 | 30 | 5 | 64 | val loss |
| Transformer | 2e-4 | 30 | 5 | 64 | val loss |

**Two stages for the U-Nets.** The decoder starts with random weights, so its first updates are large and noisy. For the first 5 epochs we freeze the encoder to protect it. Then we train everything for 15 epochs, with a 10 times smaller learning rate for the encoder.

**Captioning details.** We use teacher forcing (the decoder sees the real previous words in training), label smoothing 0.1 and gradient clipping. Dropout is 0.3 for the LSTM and 0.1 for the Transformer.

## Classification: from scratch vs transfer learning

!tab[cls] Classification results. Random guessing would give 0.5%.

| Model | Trainable params | Train acc | Best val acc | Test acc | Macro F1 | Time |
|---|---|---|---|---|---|---|
| Scratch CNN (baseline) | 4.82M | 47.3% | 38.3% (epoch 39) | 40.2% | 38.8% | about 21 min |
| ResNet-50 frozen | 0.41M | 81.9% | 61.0% (epoch 11) | 64.3% | 64.0% | 9.6 min |
| **ResNet-50 fine-tuned** | 23.9M | 99.1% | **82.0%** (epoch 16) | **82.9%** | **82.9%** | 13.3 min |
| ResNet-50 tuned | 23.9M | 99.4% | 81.3% (epoch 11) | 81.8% | 81.8% | 10.7 min |

- **Scratch CNN:** 40.2% is about 80 times better than guessing, but still low. With about 27 images per species, the network can't learn the small details. The right species is in its top 5 guesses for 72% of the test images.
- **Frozen ResNet-50:** training just one layer on top of ImageNet features already adds 24 points.
- **Fine-tuned ResNet-50:** letting all layers adapt to birds adds another 18.6 points. Train accuracy reaches 99%, so it memorized the training set, but the validation loss did not go up.

!fig[clscurves] scratch_baseline_curves.png 72 | cls_resnet50_frozen.png 72 | cls_resnet50_finetune.png 72 :: Loss and accuracy curves. From top to bottom: scratch CNN, frozen ResNet-50, fine-tuned ResNet-50.

## Colorization experiments

We asked three questions. The metrics are explained in Section 7.

!tab[color] Colorization on the test set. Colorfulness should be close to the real photos, which have 38.5.

| Model | Val L1 | PSNR (dB) | SSIM | MAE | Colorfulness |
|---|---|---|---|---|---|
| Gray photo (baseline) | – | 22.60 | 0.924 | 14.91 | 0.0 |
| Scratch-CNN U-Net, L1 | 0.0696 | 23.63 | 0.926 | 12.59 | 18.1 |
| ResNet-50 U-Net (ImageNet), L1 | 0.0627 | 24.33 | 0.930 | 11.37 | 24.8 |
| ResNet-50 U-Net (CUB), L1 | **0.0625** | **24.40** | **0.930** | **11.34** | 24.5 |
| **ResNet-50 U-Net, color bins** | 0.0769 | 22.66 | 0.919 | 13.46 | **38.9** |

**1. Does a pretrained encoder help?** Yes. The ResNet-50 U-Net is about 0.8 dB better than the scratch one, and better on 65% of the test images. Training took 24 and 23 minutes.

**2. Does our Milestone 1 bird training help colorization?** No, not in a way we can measure. Starting from our bird encoder or from plain ImageNet gives almost the same result (24.40 vs 24.33 dB). We think this is because classification needs the details that separate species, while colorization mostly needs to know what a region is (sky, water, branch, feathers), and ImageNet features already know that.

**3. Can another loss fix the dull colors?** Yes, but it has a price. Our L1 models reach only about 64% of the real colorfulness. With the color-bin loss the colorfulness goes from 24.8 to 38.9, almost the same as the real photos, but the PSNR drops by 1.7 dB (@fig:l1bins).

!fig[colorcurves] color_resnet50_imagenet_unet.png 36 | color_resnet50_imagenet_bins.png 60 :: Training curves of the ImageNet U-Net with L1 (left) and with color bins (right).

!fig[l1bins] color_compare_l1_vs_bins.png 66 :: The same U-Net with the L1 loss and with color bins, on 8 test birds. The Western Meadowlark and the Nashville Warbler become yellow with bins, but the bins also add wrong colors, for example on the Black-billed Cuckoo.

## Captioning experiments

!tab[captrain] Training of the two decoders on frozen ResNet-50 features.

| Decoder | Parameters | Best epoch | Best val loss | Val perplexity | Val word accuracy |
|---|---|---|---|---|---|
| LSTM + attention | 6.73M | 29 of 30 | **1.979** | 7.2 | 54.5% |
| Transformer | 14.92M | 30 of 30 | 2.066 | 7.9 | 52.0% |

!fig[capcurves] cap_lstm_attention.png 72 | cap_transformer.png 72 :: Training curves of the LSTM (top) and the Transformer (bottom). Train and val stay close, so there is no clear overfitting.

!tab[cap] Captioning on the test set, scored against all 10 human captions.

| Decoder | Decoding | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Different captions |
|---|---|---|---|---|---|---|---|
| LSTM | greedy | 0.919 | 0.532 | 0.325 | 0.638 | 0.505 | 857 |
| **LSTM (final)** | **beam 3** | 0.922 | 0.677 | 0.402 | 0.754 | 0.801 | 117 |
| LSTM | beam 5 | **0.923** | 0.676 | **0.403** | **0.755** | **0.804** | 105 |
| Transformer | greedy | 0.899 | 0.504 | 0.320 | 0.624 | 0.471 | **915** |
| Transformer | beam 3 | 0.917 | **0.679** | 0.400 | 0.753 | 0.780 | 80 |
| Transformer | beam 5 | 0.918 | 0.678 | 0.400 | 0.753 | 0.782 | 80 |

- **Beam search beats greedy** on every metric, and beam 3 and beam 5 are almost the same.
- **The two decoders are very close.** We trained each one only once, so we can't say that one architecture is really better.

**Does a better encoder help captioning?** We trained the same LSTM on the features of our scratch CNN (@tab:capenc). ResNet-50 is better, but the difference is much smaller than in classification, where it doubles the accuracy. A CUB caption mostly needs the colors of the wings and belly, and even the scratch CNN can see those.

!tab[capenc] The same LSTM decoder on the features of two encoders.

| Encoder (classification accuracy) | Val loss | Greedy CIDEr | Beam 3 BLEU-4 | Beam 3 CIDEr |
|---|---|---|---|---|
| Scratch CNN (40.2%) | 2.025 | 0.389 | 0.665 | 0.729 |
| ResNet-50 fine-tuned (82.9%) | **1.979** | **0.505** | **0.677** | **0.801** |

# Hyperparameter Tuning

We tuned the learning rate and weight decay of the fine-tuned ResNet-50 with two methods. Each trial was 5 epochs, started from the same seed and used only train and validation.

!tab[space] Search spaces.

| Method | Learning rate | Weight decay | Trials |
|---|---|---|---|
| Grid search | {1e-4, 3e-4} | {1e-4, 1e-3} | all 4 combinations |
| Random search | between 1e-4 and 3e-4, log-uniform | between 1e-4 and 1e-3, log-uniform | 4 random points |

!tab[tuning] Grid search vs random search.

| Method | Best learning rate | Best weight decay | Best val acc (5 epochs) | Time |
|---|---|---|---|---|
| Grid | 3e-4 | 1e-4 | 79.5% | 12.5 min |
| Random | 1.35e-4 | 1.67e-4 | 79.7% | 12.6 min |

Both methods gave almost the same result in the same time. With only 2 settings and 4 trials this is not surprising. Random search should help more when there are more settings to tune [@bergstra].

**Baseline vs tuned.** We trained the best setting (from random search) for the full schedule. It got 81.3% on validation and 81.8% on test, which is a bit **worse** than our first setting (82.0% and 82.9%). We see three reasons:

1. The trials had only 5 epochs, and the best setting after 5 epochs is not always the best after 20.
2. The trials with learning rates between 1.35e-4 and 3e-4 were all between 78.2% and 79.7%. On 600 images, 1 point is only 6 images, so this is mostly noise.
3. Our first learning rate (1e-4) was already good.

We did not run a search for colorization or captioning, because tuning was optional in Milestone 2. There we used our time to compare encoders, losses, decoders and decoding methods instead.

# Experiment Tracking

We used **MLflow**. Each run saves its full config, the loss and metrics of every epoch, and files such as curves and sample predictions. @fig:mlruns shows the Milestone 2 runs, and @fig:mlcls, @fig:mlcolor and @fig:mlcap show one training run for each task.

!fig[mlruns] mlflow_runs.png 82 :: The Milestone 2 runs in MLflow.

!fig[mlcls] mlflow_cls_scratch.png 66 :: Classification: the scratch CNN run in MLflow (cropped screenshot).

!fig[mlcolor] mlflow_color_bins.png 66 :: Colorization: the color-bins run. The small jump at epoch 6 is where the encoder is unfrozen.

!fig[mlcap] mlflow_cap_scratch.png 66 :: Captioning: the LSTM on scratch-CNN features. Val loss goes down smoothly, but val BLEU-4 jumps around, so we used the val loss to choose the best epoch.

**What is missing.** We trained on different Kaggle and Colab accounts, and each one had its own MLflow database. The database in our repository has the runs shown here. It does not have the ResNet-50 classification and tuning runs, the first two U-Nets, or the two main caption decoders. For those we have the saved curves, checkpoints and numbers in this report. Next time we would use one shared tracking server from the first day.

# Evaluation

## Classification metrics

- **Accuracy:** how many test images get the right species.
- **Top-5 accuracy:** how often the right species is in the first 5 guesses.
- **Macro precision, recall and F1:** calculated for each species and then averaged, so a species with 11 test images counts as much as one with 30.

Our final model has 82.9% for both accuracy and macro F1. Because they are equal, we know it is not only good on the species with more images. With 5,794 test images, the accuracy has an uncertainty of about ±1 point.

## Colorization metrics

All metrics compare two images with the **same lightness**: one with our colors and one with the real colors. So every difference comes from the colors.

!tab[colormetrics] What the colorization metrics measure.

| Metric | What it measures | Better |
|---|---|---|
| PSNR (dB) | pixel error on a log scale; 3 dB more is about half the squared error | higher |
| SSIM | how similar the local structure and contrast are | higher, up to 1 |
| MAE | average difference per pixel, from 0 to 255 | lower |
| Colorfulness [@hasler] | how vivid the colors are; 0 is gray | close to the real photos (38.5) |

**What our scores mean.** Even the gray photo gets 22.60 dB, because the lightness is already given. So we should look at the distance to this baseline and not at the PSNR alone. Our best L1 model is 1.8 dB above it.

PSNR and MAE also **reward safe colors**. If a feather could be red or blue, a dull color in between has a smaller average error than a brave wrong guess. Colorfulness shows this problem, and that is why we need both kinds of metrics.

**Where it fails.** The hardest species are the most colorful ones, like the Scarlet Tanager (about 19.9 dB) and the hummingbirds. The easiest are white and gray seabirds, like the Pacific Loon (about 30.4 dB). The 5 worst images all have very strong colors that the L1 model paints in beige and gray (@fig:worst).

!fig[worst] color_worst5_resnet50.png 45 | color_species_psnr_resnet50.png 52 :: ResNet-50 U-Net with L1. Left: the 5 worst test images by PSNR. Right: the hardest and easiest species.

**When do the color bins help?** They win on the quarter of the photos with the most color (20.7 vs 20.3 dB) and lose most on the dullest quarter (24.2 vs 28.5 dB). Yellow birds come out yellow, but the model also invents colors, like a yellow head on a white kittiwake (@fig:binswl).

!fig[binswl] color_bins_wins.png 48 | color_bins_loses.png 48 :: Images where the color-bins model wins the most (left) and loses the most (right) against L1.

## Captioning metrics

!tab[capmetrics] What the captioning metrics measure. We used the official COCO code (`pycocoevalcap`).

| Metric | What it measures |
|---|---|
| BLEU-n [@bleu] | how many of our 1- to n-word sequences appear in the human captions |
| METEOR [@meteor] | word matches, also counting stems and synonyms |
| ROUGE-L [@rouge] | the longest common word sequence, with gaps allowed |
| CIDEr [@cider] | n-gram matches where common phrases count less and specific phrases count more |

**Are our scores really that good?** A CIDEr of 0.801 looks high, so we tested some captions that don't come from our model in a normal way (@tab:sanity).

!tab[sanity] Checking what the caption scores mean (test set, 10 references).

| Captions | BLEU-4 | METEOR | CIDEr |
|---|---|---|---|
| The same sentence for every image: "this bird has wings that are brown and has a white belly" | 0.576 | 0.344 | 0.400 |
| Our beam 3 captions, shuffled between images | 0.538 | 0.329 | 0.316 |
| Our greedy captions | 0.532 | 0.325 | 0.505 |
| Our beam 3 captions | 0.677 | 0.402 | 0.801 |
| A real human caption (against the other 9) | 0.232 | 0.270 | 0.229 |

This taught us a lot:

- **The model does look at the image.** When we give the captions to the wrong images, CIDEr falls from 0.801 to 0.316.
- **But a large part of the score is the template.** One fixed sentence gets a better BLEU-4 than our greedy captions, and a real human caption scores much lower than our model. This does not mean that our model describes birds better than people.
- **Beam search mostly repeats training captions.** 99.6% of the beam 3 captions exist word for word in the training set, and 87% contain "wings that are".

The reason is in the dataset. Captions 1–5 of each image are free descriptions, and captions 6–10 are much more repetitive. If we score only against captions 1–5, **greedy is twice as good as beam 3** (CIDEr 0.441 vs 0.219). So beam search wins only because of the repetitive half.

!fig[capsamples] cap_samples_report.png 76 :: Test birds with our greedy and beam 3 captions and 3 of the 10 human captions.

**Good and bad cases.** It works well for birds with one or two strong colors, like the Blue Jay. It fails when something doesn't fit the template: the red-brown belly of the Ringed Kingfisher becomes "white" (@fig:capsamples). Greedy sometimes repeats itself ("a brown crown a white belly and a brown crown"), which happens in 11% of its captions.

# Explainability

## Grad-CAM for classification

We wrote Grad-CAM [@gradcam] ourselves with PyTorch hooks. It shows which regions of the image made the score of a species go up. We take the last convolutional layer, calculate one weight for each channel from the gradients, and add the channels together:

<p class="eq">α<sub>k</sub> = average over all positions of ∂y<sup>c</sup> / ∂A<sup>k</sup> &emsp;&emsp; heatmap = ReLU ( Σ<sub>k</sub> α<sub>k</sub> A<sup>k</sup> )</p>

Here A<sup>k</sup> is channel k of the feature map and y<sup>c</sup> is the score of species c. ReLU keeps only the regions that support the species.

!fig[camres] gradcam_resnet50_correct.png 49 | gradcam_resnet50_wrong.png 49 :: Fine-tuned ResNet-50: correct (left) and wrong (right) predictions.

!fig[camscr] gradcam_scratch_correct.png 49 | gradcam_scratch_wrong.png 49 :: Scratch CNN: correct (left) and wrong (right) predictions.

**Correct predictions.** ResNet-50 looks at the body, breast and wing pattern, for example the stripes of the Black-and-white Warbler. The background stays cold, and the confidence is high (92–100%).

**Wrong predictions of ResNet-50.** The confidence is lower (41–75%). Most mistakes are lookalikes, like Common Tern and Forster's Tern. Sometimes it looks at the wrong place, like the legs and the perch of an Ovenbird. A Bank Swallow in flight was called a Pomarine Jaeger because only the shape of the wings was visible.

**Wrong predictions of the scratch CNN.** It often looks at the **background**. For an Elegant Tern it looks at the water and says Horned Grebe, which is another water bird. So it learned shortcuts like "water means water bird".

@fig:camcmp compares both models on the same images. On the Brown Thrasher the scratch CNN is wrong, while ResNet-50 is right and looks at the spotted breast. But Grad-CAM is not a proof: ResNet-50 also got a Red-breasted Merganser right while its attention was spread over the water.

!fig[camcmp] gradcam_scratch_vs_resnet50.png 40 :: The same test images with both models. Left: input. Middle: scratch CNN. Right: fine-tuned ResNet-50.

## Most confused species

!tab[confused] The 5 species pairs that each model mixes up the most (number of mistakes on the test set, both directions).

| # | Scratch CNN | Fine-tuned ResNet-50 |
|---|---|---|
| 1 | Eared Grebe – Horned Grebe (13) | Long-tailed Jaeger – Pomarine Jaeger (15) |
| 2 | Arctic Tern – Common Tern (13) | Chuck-will's-widow – Whip-poor-will (14) |
| 3 | Loggerhead Shrike – Great Grey Shrike (12) | Brandt's Cormorant – Pelagic Cormorant (14) |
| 4 | Arctic Tern – Forster's Tern (12) | Acadian Flycatcher – Yellow-bellied Flycatcher (12) |
| 5 | Blue-winged Warbler – Prothonotary Warbler (12) | Arctic Tern – Common Tern (12) |

All ResNet-50 pairs are species from the same family that look almost the same, so these are understandable mistakes. The scratch CNN also mixes up birds that only share a color, like two yellow warblers. This suggests that it depends on color more than on shape.

## Attention maps for captioning

The LSTM gives us attention weights for every word (@fig:att). For words that describe the bird, it looks at the right part: the wing for "wings" and "blue", and the breast for "white". For words like "and" it looks at the background, because it doesn't need the image for them. Like Grad-CAM, the maps are only 7×7, so they show regions and not small details.

!fig[att] cap_attention_blue_jay.png 82 :: Where the LSTM looks for each word of the caption of a Blue Jay.

# Benchmarking

## Classification: published results

We compared with papers that use the same test set, the same metric and only image labels.

!tab[benchcls] Our classifier vs published results on CUB-200-2011.

| Model | Image size | Epochs | Test accuracy |
|---|---|---|---|
| **ResNet-50 fine-tuned (ours)** | 224 | 20 | **82.9%** |
| ResNet-50, Li et al. [@dtram] | 224 | 90 | 81.5% |
| ResNet-50, Li et al. [@dtram] | 448 | 90 | 84.5% |
| ResNet-50, Xie et al. [@cut] | 448 | 95 | 85.3% |
| NTS-Net [@nts] | 448 | – | 87.5% |

At the same image size our result is about the same as the published one. We are 1.4 points higher, probably because of better ImageNet weights and partly because of noise. The higher results use 448×448 images, and Li et al. measured that the bigger size alone gives 3 points. This makes sense, because an eye ring or a wing bar is only a few pixels wide at 224.

## Colorization: Zhang et al.

We did not find published colorization results on CUB, so we ran two open-source models [@zhang16, @zhang17] on **our test images with our own metric code**.

!tab[benchcolor] Our colorizers vs open-source models on the CUB test set.

| Model | Trained on | PSNR (dB) | SSIM | MAE | Colorfulness |
|---|---|---|---|---|---|
| Gray photo | – | 22.60 | 0.924 | 14.91 | 0.0 |
| Zhang et al. ECCV16 | 1.3M ImageNet images | 21.85 | 0.915 | 15.02 | **39.6** |
| Zhang et al. SIGGRAPH17 | 1.3M ImageNet images | 23.62 | 0.925 | 12.35 | 29.4 |
| ResNet-50 U-Net, L1 (ours) | 5.4k bird images | **24.40** | **0.930** | **11.34** | 24.5 |
| ResNet-50 U-Net, color bins (ours, final) | 5.4k bird images | 22.66 | 0.919 | 13.46 | 38.9 |

Our L1 model has the best pixel scores, although we used far fewer images. One reason is that our models only have to know birds and their backgrounds. ECCV16 has the most vivid colors, but it is below the gray baseline in PSNR, because it makes brave mistakes. Our color-bins model is almost as vivid and has a higher PSNR. To know which one really *looks* better we would have to ask people, and we did not do that.

## Captioning: BLIP and published results

We ran BLIP [@blip], a general captioning model, on the same images without training it on CUB.

!tab[benchcap] Our captioner vs BLIP (test set, 10 references).

| Model | BLEU-1 | BLEU-4 | METEOR | CIDEr | Different captions |
|---|---|---|---|---|---|
| BLIP-base, not trained on CUB | 0.444 | 0.078 | 0.133 | 0.037 | **1,439** |
| One fixed sentence | 0.874 | 0.576 | 0.344 | 0.400 | 1 |
| **LSTM, beam 3 (ours, final)** | **0.922** | **0.677** | **0.402** | **0.801** | 117 |

This is **not a fair fight**. BLIP describes the scene ("a small bird perched on a branch of a tree"), while CUB captions describe the parts of the bird. Even one fixed sentence in the CUB style beats BLIP. So these numbers show that our model learned the CUB style, not that it understands images better.

The only published CUB caption scores we found are from Hendricks et al. [@hendricks], with 5 captions per image. Against the first 5 captions, our greedy LSTM gets METEOR 27.6 and CIDEr 44.1, close to their plain description model (27.7 and 42.0). Our beam 3 model is clearly lower there (22.6 and 21.9). The comparison is only rough, because we don't know if they used the same 5 captions.

# Final Selection

!tab[final] The final model for each task.

| Task | Final model | Test result | Why |
|---|---|---|---|
| Classification | ResNet-50, fine-tuned, first settings | 82.9% accuracy, 82.9% macro F1 | Best validation accuracy (82.0%) |
| Colorization | ResNet-50 U-Net with color bins | colorfulness 38.9 (real: 38.5), PSNR 22.66 dB | Colors as vivid as the real photos |
| Captioning | LSTM with attention, beam 3 | CIDEr 0.801, BLEU-4 0.677 | Best mix of validation scores, size and speed |

**Classification.** We chose by validation accuracy and not by test accuracy. The tuned model was slightly worse, so we kept the first one.

**Colorization.** This was the hardest choice, because no model is best at everything. We chose the color bins because the goal of colorization is believable colors, and the L1 models are too dull. The price is 1.7 dB of PSNR and sometimes invented colors. This final model starts from the plain ImageNet ResNet-50 and not from our bird encoder, because our experiment showed no real difference between the two. If pixel accuracy is more important, the L1 ResNet-50 U-Net with the bird encoder is the better choice (24.40 dB). We have to be honest that we compared the colorfulness of these models **on the test set**, so this choice is not as clean as the other two.

**Captioning.** On validation, the LSTM and the Transformer are almost equal (CIDEr 0.774 and 0.762 with beam 3). We took the LSTM because it has a lower validation loss, less than half the parameters, faster decoding, and attention maps. Beam 5 was only 0.007 better than beam 3, so we took the smaller one. For more varied captions, greedy is the better option.

# Failures and Limitations

## What did not work

!tab[failures] What did not work, why we think so, and what we would try next.

| What happened | Why we think so | What we would try next |
|---|---|---|
| Tuning did not improve the classifier | Trials of 5 epochs are too short, and 600 validation images are too few to see small differences | Longer trials and several seeds |
| The scratch CNN stopped at 40% and looks at the background | Too few images per species and no earlier knowledge | Stronger augmentation such as CutMix, residual connections |
| L1 colorization gives dull colors | The safe color has the smallest average error | We tried color bins, see the next row |
| Color bins invent colors on gray birds | The loss gives rare colors more weight | A weaker weighting, or a mix of both losses |
| Bird training did not help colorization | Colorization needs to know regions, not species | Train the encoder on both tasks together |
| Captions repeat one template | Half of the human captions are repetitive, and beam search looks for the most likely sentence | Train only on captions 1–5, or sample the words |
| Val BLEU-4 was too noisy to choose the best epoch | Only 600 validation images | A larger validation set |

## Other limitations

- **One run per model.** We did not repeat the runs with other seeds, so small differences between models could be luck.
- **Image size.** We used 224×224 for everything. 448×448 should help classification, but it needs about 4 times more computation.
- **Training length.** Some models, like the first two U-Nets and the caption decoders, had their best epoch at the very end or close to it, so longer training could help a little.
- **The test set in colorization.** As we said in the last section, we should have compared the colorfulness on validation.
- **No "unknown" answer.** The classifier always picks one of the 200 species, even if the photo shows another bird or no bird.
- **No human study.** We did not ask people to rate the colors or the captions.

## Engineering problems

- MLflow crashed on Windows when the user folder had a space in its name, so we set the database path ourselves.
- The rule `data/` in `.gitignore` also hid our code folder `src/data/`.
- Two ResNet-50 runs had the same name and would have overwritten each other. Now runs are named after their config file.
- The species list in the dataset is not in alphabetical order, so sorting it would give wrong names.
- For the frozen ResNet-50, our Grad-CAM got no gradients. We fixed it by asking for gradients on the input image.
- The first trainer could only use one learning rate, so we had to extend it for the two-stage training of the U-Nets.

# Team Contributions

Each person worked on their own branch and merged it into `main` with pull requests.

!tab[team] Who did what.

| Member | Milestone 1 | Milestone 2 |
|---|---|---|
| Jana Hany Elshafie (22P0235) | Project structure, configs, dataset class, validation split, MLflow, command line | Colorization metrics and evaluation, ImageNet encoder and color-bins experiments, benchmark with Zhang et al., `predict` |
| Habeba Adel Sallam (22P0259) | EDA, duplicate search, caption cleaning, preprocessing and augmentation | U-Net colorizer, L1 loss, two-stage training, training of the first two colorization models |
| Nouran Mokhtar Elsayed (22P0254) | Scratch CNN, training loop, metrics, baseline run | Feature cache, LSTM and Transformer decoders, greedy decoding, training of both decoders |
| Mohamed Yehia Zakaria (22P0064) | ResNet-50 (frozen and fine-tuned), grid and random search | Lab color data, vocabulary and caption data, shared trainer for all tasks, integration |
| Abdallah Belal Momen (22P0036) | Grad-CAM, `predict` and `analyze`, error analysis, benchmark | Beam search, caption metrics, attention maps, scratch-feature experiment, benchmark with BLIP, `predict` |

# References

- [wah] C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. *The Caltech-UCSD Birds-200-2011 Dataset.* Technical Report CNS-TR-2011-001, Caltech, 2011.
- [reed] S. Reed, Z. Akata, H. Lee, B. Schiele. *Learning Deep Representations of Fine-Grained Visual Descriptions.* CVPR 2016.
- [resnet] K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- [unet] O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- [zhang16] R. Zhang, P. Isola, A. A. Efros. *Colorful Image Colorization.* ECCV 2016. Code: github.com/richzhang/colorization
- [zhang17] R. Zhang, J.-Y. Zhu, P. Isola, X. Geng, A. S. Lin, T. Yu, A. A. Efros. *Real-Time User-Guided Image Colorization with Learned Deep Priors.* SIGGRAPH 2017.
- [sat] K. Xu, J. Ba, R. Kiros, K. Cho, A. Courville, R. Salakhutdinov, R. Zemel, Y. Bengio. *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.* ICML 2015.
- [attention] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin. *Attention Is All You Need.* NeurIPS 2017.
- [adamw] I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019.
- [sgdr] I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR 2017.
- [bergstra] J. Bergstra, Y. Bengio. *Random Search for Hyper-Parameter Optimization.* JMLR 13, 2012.
- [hasler] D. Hasler, S. Süsstrunk. *Measuring Colorfulness in Natural Images.* Human Vision and Electronic Imaging VIII, SPIE 5007, 2003.
- [bleu] K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002.
- [meteor] M. Denkowski, A. Lavie. *Meteor Universal: Language Specific Translation Evaluation for Any Target Language.* WMT 2014.
- [rouge] C.-Y. Lin. *ROUGE: A Package for Automatic Evaluation of Summaries.* 2004.
- [cider] R. Vedantam, C. L. Zitnick, D. Parikh. *CIDEr: Consensus-based Image Description Evaluation.* CVPR 2015. Code: github.com/salaniz/pycocoevalcap
- [gradcam] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
- [dtram] Z. Li, Y. Yang, X. Liu, F. Zhou, S. Wen, W. Xu. *Dynamic Computational Time for Visual Attention.* arXiv:1703.10332, 2017.
- [cut] T. Xie, X. Cheng, X. Wang, M. Liu, J. Deng, T. Zhou, M. Liu. *Cut-Thumbnail: A Novel Data Augmentation for Convolutional Neural Network.* ACM Multimedia 2021.
- [nts] Z. Yang, T. Luo, D. Wang, Z. Hu, J. Gao, L. Wang. *Learning to Navigate for Fine-grained Classification.* ECCV 2018.
- [blip] J. Li, D. Li, C. Xiong, S. Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML 2022. Model: Salesforce/blip-image-captioning-base
- [hendricks] L. A. Hendricks, Z. Akata, M. Rohrbach, J. Donahue, B. Schiele, T. Darrell. *Generating Visual Explanations.* ECCV 2016.

**Tools and models:** PyTorch and torchvision (ResNet-50 `IMAGENET1K_V2` weights), Hugging Face datasets and transformers, MLflow, scikit-learn, scikit-image, ImageHash, Matplotlib.

**Our code:** github.com/janaelshafie/plumage. The README explains the setup and gives the commands for training and inference.
