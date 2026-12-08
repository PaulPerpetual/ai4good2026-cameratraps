"""The frozen backbones George extracted features with: photo in, one feature vector out.

DINOv2 and ResNet-50 are the team's wrappers (`iwildcam.backbones`): DINOv2 gives
[class token, mean patch token] (2 x 384 for S, 2 x 768 for B, 2 x 1024 for L); ResNet-50
the global average pool (2048). Only MobileNetV3-Large, used in the compute-cost study, is
added here. None of these was trained on iWildCam.
"""
import torch.nn as nn
import torchvision.models as tvm

from iwildcam.backbones import _DinoV2, _ResNet50
from settings import BACKBONES


class _MobileNetV3(nn.Module):
    """Global average pool before ImageNet's classifier (960 numbers)."""

    def __init__(self):
        super().__init__()
        self.body = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        self.body.classifier = nn.Identity()

    def forward(self, images):
        return self.body(images)


def backbone(name: str) -> nn.Module:
    """The frozen feature extractor called `name` (a key of settings.BACKBONES)."""
    if name == "resnet50":
        return _ResNet50()
    if name == "mobilenetv3":
        return _MobileNetV3()
    return _DinoV2(BACKBONES[name])
