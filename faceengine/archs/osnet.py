"""OSNet-AIN (Zhou et al., "Learning Generalisable Omni-Scale Representations for Person Re-Identification").

Re-implementation of torchreid's `osnet_ain_x1_0`, state-dict compatible with the torchreid
multi-source checkpoints (as redistributed by LibreYOLO/LibreReID-osnet, classifier stripped).
Input: RGB 256x128, ImageNet mean/std. Output: 512-d feature (L2-normalise downstream).
"""
import torch
import torch.nn.functional as F
from torch import nn


class ConvLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1, padding=0, groups=1, IN=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False, groups=groups)
        self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, cin, cout, stride=1, bn=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(cout) if bn else None

    def forward(self, x):
        x = self.conv(x)
        return self.bn(x) if self.bn is not None else x


class LightConv3x3(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv2(self.conv1(x))))


class LightConvStream(nn.Module):
    def __init__(self, cin, cout, depth):
        super().__init__()
        layers = [LightConv3x3(cin, cout)] + [LightConv3x3(cout, cout) for _ in range(depth - 1)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class ChannelGate(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // reduction, 1, bias=True)
        self.fc2 = nn.Conv2d(c // reduction, c, 1, bias=True)

    def forward(self, x):
        g = F.adaptive_avg_pool2d(x, 1)
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(g))))
        return x * g


class _OSBase(nn.Module):
    def __init__(self, cin, cout, reduction=4, T=4, conv3_bn=True):
        super().__init__()
        mid = cout // reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout, bn=conv3_bn)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None

    def _residual(self, x):
        x1 = self.conv1(x)
        x2 = 0
        for stream in self.conv2:
            x2 = x2 + self.gate(stream(x1))
        return self.conv3(x2)


class OSBlock(_OSBase):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, conv3_bn=True)

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        return F.relu(self._residual(x) + identity)


class OSBlockINin(_OSBase):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, conv3_bn=False)
        self.IN = nn.InstanceNorm2d(cout, affine=True)

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        return F.relu(self.IN(self._residual(x)) + identity)


class OSNetAIN(nn.Module):
    def __init__(self, channels=(64, 256, 384, 512), feature_dim=512):
        super().__init__()
        blocks = [[OSBlockINin, OSBlockINin], [OSBlock, OSBlockINin], [OSBlockINin, OSBlock]]
        c = channels
        self.conv1 = ConvLayer(3, c[0], 7, stride=2, padding=3, IN=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._make_layer(blocks[0], c[0], c[1])
        self.pool2 = nn.Sequential(Conv1x1(c[1], c[1]), nn.AvgPool2d(2, stride=2))
        self.conv3 = self._make_layer(blocks[1], c[1], c[2])
        self.pool3 = nn.Sequential(Conv1x1(c[2], c[2]), nn.AvgPool2d(2, stride=2))
        self.conv4 = self._make_layer(blocks[2], c[2], c[3])
        self.conv5 = Conv1x1(c[3], c[3])
        self.fc = nn.Sequential(nn.Linear(c[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU())

    @staticmethod
    def _make_layer(blocks, cin, cout):
        return nn.Sequential(blocks[0](cin, cout), *[b(cout, cout) for b in blocks[1:]])

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.conv5(self.conv4(x))
        v = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(v)


def load_osnet_ain_x1_0(path: str) -> OSNetAIN:
    model = OSNetAIN()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval()
