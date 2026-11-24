"""InsightFace (arcface_torch) IResNet + eDifFIQA quality head.

State-dict compatible with LSIbabnikz/eDifFIQA_{S,M,L} (keys `base_model.*` and `mlp.*`).
eDifFIQA (Babnik et al., TBIOM 2024): input RGB 112x112 ArcFace-aligned, (x/255-0.5)/0.5; output a
scalar quality (higher = better), trained on DifFIQA diffusion-derived quality labels.
"""
import torch
from torch import nn


def conv3x3(i, o, stride=1):
    return nn.Conv2d(i, o, 3, stride, 1, bias=False)


class IBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05)
        self.conv1 = conv3x3(inplanes, planes)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-05)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn3 = nn.BatchNorm2d(planes, eps=1e-05)
        self.downsample = downsample

    def forward(self, x):
        idt = self.downsample(x) if self.downsample is not None else x
        out = self.bn3(self.conv2(self.prelu(self.bn2(self.conv1(self.bn1(x))))))
        return out + idt


class IResNet(nn.Module):
    def __init__(self, layers, num_features=512):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, eps=1e-05)
        self.prelu = nn.PReLU(64)
        self.layer1 = self._make_layer(64, layers[0], 2)
        self.layer2 = self._make_layer(128, layers[1], 2)
        self.layer3 = self._make_layer(256, layers[2], 2)
        self.layer4 = self._make_layer(512, layers[3], 2)
        self.bn2 = nn.BatchNorm2d(512, eps=1e-05)
        self.dropout = nn.Dropout(p=0.0)
        self.fc = nn.Linear(512 * 7 * 7, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=1e-05)

    def _make_layer(self, planes, blocks, stride):
        down = None
        if stride != 1 or self.inplanes != planes:
            down = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                                 nn.BatchNorm2d(planes, eps=1e-05))
        layers = [IBasicBlock(self.inplanes, planes, stride, down)]
        self.inplanes = planes
        layers += [IBasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.prelu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.bn2(x), 1)
        return self.features(self.fc(self.dropout(x)))


ARCH = {"r18": [2, 2, 2, 2], "r50": [3, 4, 14, 3], "r100": [3, 13, 30, 3]}


class MLP(nn.Module):
    def __init__(self, i=512, h=1024, o=1):
        super().__init__()
        self.l1 = nn.Linear(i, h)
        self.ac = nn.GELU()
        self.l2 = nn.Linear(h, o)

    def forward(self, x):
        return self.l2(self.ac(self.l1(x)))


class EDifFIQA(nn.Module):
    def __init__(self, arch="r100"):
        super().__init__()
        self.base_model = IResNet(ARCH[arch])
        self.mlp = MLP()

    def forward(self, x):
        return self.mlp(self.base_model(x))


def load_ediffiqa(path: str, arch="r100") -> EDifFIQA:
    m = EDifFIQA(arch)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return m.eval()
