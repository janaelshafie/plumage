"""Colorization model (Milestone 2): a U-Net whose encoder is our Milestone 1 encoder.

Input:  L, the gray image, [B, 1, H, W] in [0, 1]          (see src/data/color.py)
Output: ab, the two color channels, [B, 2, H, W] in [-1, 1] (tanh)

    L ──► repeat to 3 channels, normalize ──► encoder.forward_skips()
                                                112²  56²  28²  14²  7²
                                                 │    │    │    │    │
    decoder (deepest first):          7² ──► up ×2, concat 14² skip, 2× Conv-BN-ReLU
                                     14² ──► up ×2, concat 28² skip, ...
                                     ...
                                    112² ──► up ×2, concat the L input (224²), ...
                                    224² ──► 1×1 conv ──► 2 channels ──► tanh = ab

The skip connections give the decoder the fine details (edges, feather texture) that the
7×7 map has lost, so colors stay inside the bird's outline. The last level gets L itself,
the only full-resolution input there is.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.color_bins import annealed_mean, downsample, load_bins
from src.data.transforms import get_mean_std
from src.models.classifier import load_checkpoint
from src.models.encoders import build_encoder


def conv_bn_relu(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    """One decoder level: upsample ×2, concatenate the skip connection, then two Conv-BN-ReLU."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.convs = nn.Sequential(
            conv_bn_relu(in_channels + skip_channels, out_channels),
            conv_bn_relu(out_channels, out_channels),
        )

    def forward(self, x, skip):
        # Upsample to the skip's exact size (= ×2 for 224×224 images). Using the skip's size
        # instead of a fixed ×2 also works for images whose side is not a multiple of 32.
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convs(torch.cat([x, skip], dim=1))


class UNetColorizer(nn.Module):
    """U-Net colorizer around any encoder that has forward_skips() and skip_channels.

    mean, std:        normalization the encoder was trained with (ImageNet or CUB stats)
    decoder_channels: output channels of each decoder level, deepest first
                      (one per skip connection, i.e. 5 for both our encoders)
    freeze_encoder:   True -> only the decoder learns (stage 1 of the two-stage training)
    """

    def __init__(self, encoder, mean, std, decoder_channels, freeze_encoder=False):
        super().__init__()
        skips = encoder.skip_channels  # shallowest first, e.g. [64, 256, 512, 1024, 2048]
        if len(decoder_channels) != len(skips):
            raise ValueError(f"decoder_channels needs {len(skips)} values, got {len(decoder_channels)}")

        self.encoder = encoder
        # Buffers: saved with the model and moved to the GPU with it, but not trained.
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

        # Skips for the decoder, deepest first. The deepest map is the decoder's input,
        # and the full-resolution L (1 channel) is the last "skip".
        decoder_skips = list(reversed(skips[:-1])) + [1]
        blocks, in_channels = [], skips[-1]
        for skip_channels, out_channels in zip(decoder_skips, decoder_channels):
            blocks.append(UpBlock(in_channels, skip_channels, out_channels))
            in_channels = out_channels
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Conv2d(in_channels, 2, kernel_size=1)

        self.set_encoder_frozen(freeze_encoder)

    def set_encoder_frozen(self, frozen):
        """Lock (or unlock) the encoder. Used to switch from stage 1 to stage 2 of training."""
        self.freeze_encoder = frozen
        for p in self.encoder.parameters():
            p.requires_grad = not frozen
        self.train(self.training)  # puts the encoder's BatchNorm in the right mode

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            # Same as Classifier: a frozen encoder's BatchNorm must not update its running stats.
            self.encoder.eval()
        return self

    def features(self, L):
        """The last decoder level's output, [B, decoder_channels[-1], H, W]: everything but the head."""
        # The encoder was trained on RGB photos: give it the gray image as 3 equal channels,
        # normalized like its training images.
        x = (L.repeat(1, 3, 1, 1) - self.mean) / self.std
        skips = self.encoder.forward_skips(x)

        x = skips[-1]
        for block, skip in zip(self.decoder, list(reversed(skips[:-1])) + [L]):
            x = block(x, skip)
        return x

    def forward(self, L):
        return torch.tanh(self.head(self.features(L)))

    def encoder_parameters(self):
        return list(self.encoder.parameters())

    def decoder_parameters(self):
        return list(self.decoder.parameters()) + list(self.head.parameters())


class BinUNetColorizer(UNetColorizer):
    """The same U-Net, but colorization as classification (Zhang et al., 2016; see
    src/data/color_bins.py): the head gives a score for each of the Q color bins.

    bin_logits(L): [B, Q, H/4, W/4] scores, used by the loss (ColorBinsTask)
    logits_to_ab:  those scores -> ab at the image size
    forward(L):    ab [B, 2, H, W] like UNetColorizer (annealed mean, upsampled), so
                   evaluation, predict and the previews work unchanged
    """

    def __init__(self, encoder, mean, std, decoder_channels, centers, weights,
                 temperature=0.38, freeze_encoder=False):
        super().__init__(encoder, mean, std, decoder_channels, freeze_encoder)
        self.temperature = temperature
        # Buffers: saved in the checkpoint, so load_colorizer gets the exact bins.
        self.register_buffer("centers", centers)        # [Q, 2] in ab units
        self.register_buffer("bin_weights", weights)    # [Q] rebalancing weights for the loss
        self.head = nn.Conv2d(self.head.in_channels, len(centers), kernel_size=1)

    def bin_logits(self, L):
        # Average the 224² features down to 56², like the target colors in the loss.
        return self.head(downsample(self.features(L)))

    def logits_to_ab(self, logits, size):
        """Bin scores -> ab (annealed mean), upsampled to the image size [H, W]."""
        ab = annealed_mean(logits, self.centers, self.temperature)
        return F.interpolate(ab, size=size, mode="bilinear", align_corners=False)

    def forward(self, L):
        return self.logits_to_ab(self.bin_logits(L), L.shape[-2:])


def build_colorizer(cfg, load_encoder_weights=True):
    """Build the colorizer from the `model:` section of the config.

    model.encoder:            resnet50 or scratch_cnn
    model.encoder_checkpoint: a Milestone 1 classifier checkpoint whose encoder we reuse.
                              Empty (null) -> plain ImageNet ResNet-50 (for the "does CUB
                              fine-tuning help?" experiment in Step 3)
    model.decoder_channels:   see UNetColorizer
    model.output:             "ab" (default, L1 regression) or "bins" (BinUNetColorizer;
                              model.bins_path and model.temperature)
    data.normalization:       must match how the encoder was trained (checked below)

    load_encoder_weights=False builds the same model with random weights and no download;
    load_colorizer() uses it, because the colorization checkpoint replaces every weight.
    """
    model_cfg = cfg["model"]
    name = model_cfg["encoder"]
    checkpoint = model_cfg.get("encoder_checkpoint")

    if load_encoder_weights and checkpoint:
        classifier, encoder_cfg = load_checkpoint(checkpoint, "cpu")
        encoder = classifier.encoder
        # A mismatch here would silently feed the encoder wrongly normalized images.
        for key, value in [("encoder", encoder_cfg["model"]["encoder"]),
                           ("normalization", encoder_cfg["data"]["normalization"])]:
            expected = name if key == "encoder" else cfg["data"]["normalization"]
            if value != expected:
                raise ValueError(f"{checkpoint} was trained with {key} '{value}', "
                                 f"but the config says '{expected}'")
    else:
        encoder = build_encoder(name, pretrained=load_encoder_weights)

    mean, std = get_mean_std(cfg)
    if model_cfg.get("output", "ab") == "bins":
        centers, weights = load_bins(model_cfg["bins_path"])
        return BinUNetColorizer(encoder, mean, std, model_cfg["decoder_channels"], centers, weights,
                                temperature=model_cfg["temperature"],
                                freeze_encoder=model_cfg.get("freeze_encoder", False))
    return UNetColorizer(encoder, mean, std, model_cfg["decoder_channels"],
                         freeze_encoder=model_cfg.get("freeze_encoder", False))


def load_colorizer(path, device):
    """Rebuild a trained colorizer from a checkpoint saved by train_model(). Returns (model, cfg).

    Needs only the colorization checkpoint, not the Milestone 1 one.
    """
    # weights_only=False: the file also holds the config dict. Only load checkpoints you trust.
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = checkpoint["config"]
    model = build_colorizer(cfg, load_encoder_weights=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, cfg
