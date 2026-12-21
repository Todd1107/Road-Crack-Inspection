"""Local dense crack model for pavement immediately outside utility covers."""
import torch
from torch import nn


def make_model():
    layers = []
    channels = 2
    for dilation in (1, 1, 2, 4, 8, 4, 2, 1):
        layers.extend([nn.Conv2d(channels, 24, 3, padding=dilation, dilation=dilation, bias=False),
                       nn.BatchNorm2d(24), nn.SiLU()])
        channels = 24
    layers.append(nn.Conv2d(channels, 1, 1))
    return nn.Sequential(*layers)


def features(gray):
    """Local contrast and the original intensity, both in the native pixel frame."""
    smooth = nn.functional.avg_pool2d(gray, 15, stride=1, padding=7, count_include_pad=False)
    return torch.cat(((smooth-gray)/20, (gray-128)/70), dim=1)
