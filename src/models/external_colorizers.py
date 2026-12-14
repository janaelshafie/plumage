"""Open-source colorizers we benchmark against (Milestone 2, Step 3).

Zhang, Isola & Efros, "Colorful Image Colorization" (ECCV 2016), and Zhang et al., "Real-Time
User-Guided Image Colorization" (SIGGRAPH 2017; used here with no user hints).
Both were trained on 1.3M ImageNet photos. Code and weights: github.com/richzhang/colorization.

Their models take L in 0..100 at 256x256 and return ab in raw units (about -110..110).
zhang_colorize() wraps them so they look exactly like our model: L [B,1,H,W] in [0, 1] ->
ab [B,2,H,W] / 128, at the input size. Then evaluate_colorizer() measures them our way.
"""

import os
import sys

import torch.nn.functional as F

ZHANG_REPO = "external/colorization"   # git clone https://github.com/richzhang/colorization.git external/colorization


def load_zhang(name):
    """name: "eccv16" or "siggraph17". Downloads the pretrained weights the first time."""
    if not os.path.isdir(os.path.join(ZHANG_REPO, "colorizers")):
        raise FileNotFoundError("Zhang et al.'s code is missing. Run:\n"
                                f"  git clone https://github.com/richzhang/colorization.git {ZHANG_REPO}")
    if ZHANG_REPO not in sys.path:
        sys.path.insert(0, ZHANG_REPO)
    import colorizers   # needs IPython (their code imports it), see requirements.txt
    builders = {"eccv16": colorizers.eccv16, "siggraph17": colorizers.siggraph17}
    return builders[name](pretrained=True).eval()


def zhang_colorize(net, size=256):
    """Wrap a Zhang et al. model as a function L -> ab with our scaling."""
    def colorize(L):
        height, width = L.shape[-2:]
        x = F.interpolate(L * 100, size=(size, size), mode="bilinear", align_corners=False)
        ab = net(x)                                                    # their resolution, raw ab units
        ab = F.interpolate(ab, size=(height, width), mode="bilinear", align_corners=False)
        return ab / 128                                                # our scaling (see ColorizationDataset)
    return colorize
