"""Image encoders. An encoder turns an image into a feature vector.

Every encoder has the same methods, so the classifier, the training loop and
Grad-CAM work with any of them:
    forward_features(x)  feature map before pooling, shape [B, C, H, W]
                         (Milestone 2 colorization also uses this)
    forward(x)           pooled feature vector, shape [B, out_dim]
    out_dim              size of that vector
    get_gradcam_layer()  the last conv layer, for Grad-CAM
    forward_skips(x)     (Milestone 2) the feature maps at every resolution, from 112x112
                         down to 7x7, for the U-Net colorizer's skip connections
    skip_channels        channels of each of those maps, in the same order

To add an encoder (e.g. pretrained ResNet-50 in Step 4), write a class like
ScratchCNN and add its name to build_encoder() at the bottom.
"""

import torch.nn as nn
from torchvision import models


def conv_block(in_channels, out_channels):
    """Two 3x3 convolutions (each followed by BatchNorm and ReLU), then a 2x2 max pool
    that halves the height and width."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    """Our CNN trained from scratch: 5 conv blocks (32 -> 512 channels), then global average pooling.

    A 224x224 image is halved 5 times: 224 -> 112 -> 56 -> 28 -> 14 -> 7,
    so the feature map is 512 x 7 x 7, and pooling turns it into 512 numbers.
    """

    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # average each 7x7 map into one number
        self.out_dim = 512
        self.skip_channels = [32, 64, 128, 256, 512]

    def forward_features(self, x):
        return self.blocks(x)

    def forward_skips(self, x):
        """The output of every block: [32x112x112, 64x56x56, 128x28x28, 256x14x14, 512x7x7]
        for a 224x224 image. The last one is the same as forward_features(x)."""
        skips = []
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        return skips

    def forward(self, x):
        x = self.forward_features(x)
        x = self.pool(x)
        return x.flatten(1)  # [B, 512, 1, 1] -> [B, 512]

    def get_gradcam_layer(self):
        # The second conv (index 3) of the last block.
        return self.blocks[-1][3]


class ResNet50Encoder(nn.Module):
    """ResNet-50 pretrained on ImageNet (1.2M photos, 1000 classes).

    We keep every layer up to layer4 and drop the last two: avgpool and fc
    (the 1000-class ImageNet layer). Our Classifier adds its own 200-species layer.

    A 224x224 image gives a 2048 x 7 x 7 feature map, and pooling turns it into 2048 numbers.

    pretrained=False skips the ImageNet download. We use it when loading our own
    checkpoint, because its weights replace the ImageNet ones anyway.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        # Downloads ~100 MB the first time when pretrained.
        resnet = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        # children() = conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = 2048
        self.skip_channels = [64, 256, 512, 1024, 2048]

    def forward_features(self, x):
        return self.backbone(x)

    def forward_skips(self, x):
        """Feature maps at every resolution, for a 224x224 image:
            stem   (conv1, bn1, relu)  64 x 112 x 112
            layer1                    256 x  56 x  56   (after the max pool)
            layer2                    512 x  28 x  28
            layer3                   1024 x  14 x  14
            layer4                   2048 x   7 x   7   (= forward_features(x))
        """
        conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4 = self.backbone
        stem = relu(bn1(conv1(x)))
        x1 = layer1(maxpool(stem))
        x2 = layer2(x1)
        x3 = layer3(x2)
        x4 = layer4(x3)
        return [stem, x1, x2, x3, x4]

    def forward(self, x):
        x = self.forward_features(x)
        x = self.pool(x)
        return x.flatten(1)  # [B, 2048, 1, 1] -> [B, 2048]

    def get_gradcam_layer(self):
        # layer4, the last block of ResNet-50.
        return self.backbone[-1]


def build_encoder(name, pretrained=True):
    """Create an encoder from its name in the config (`model.encoder`).

    pretrained only matters for pretrained encoders (ResNet-50); ScratchCNN always starts random.
    """
    if name == "scratch_cnn":
        return ScratchCNN()
    if name == "resnet50":
        return ResNet50Encoder(pretrained)
    raise ValueError(f"Unknown encoder: {name}")
