"""IR-ResNet backbone used by AdaFace (CVLface port), trimmed to inference essentials.

State-dict compatible with `minchul/cvlface_adaface_ir101_webface12m` (keys prefixed `net.`).
"""
from collections import namedtuple

import torch
from torch import nn


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class BasicBlockIR(nn.Module):
    def __init__(self, in_channel, depth, stride):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channel, depth, (1, 1), stride, bias=False), nn.BatchNorm2d(depth))
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            nn.BatchNorm2d(depth),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            nn.BatchNorm2d(depth))

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class _Bottleneck(namedtuple("Block", ["in_channel", "depth", "stride"])):
    pass


def _get_block(in_channel, depth, num_units, stride=2):
    return [_Bottleneck(in_channel, depth, stride)] + [_Bottleneck(depth, depth, 1) for _ in range(num_units - 1)]


_UNITS = {18: (2, 2, 2, 2), 50: (3, 4, 14, 3), 100: (3, 13, 30, 3)}


class Backbone(nn.Module):
    def __init__(self, num_layers=100, output_dim=512):
        super().__init__()
        u = _UNITS[num_layers]
        blocks = [_get_block(64, 64, u[0]), _get_block(64, 128, u[1]),
                  _get_block(128, 256, u[2]), _get_block(256, 512, u[3])]
        self.input_layer = nn.Sequential(nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        self.output_layer = nn.Sequential(nn.BatchNorm2d(512), nn.Dropout(0.4), Flatten(),
                                          nn.Linear(512 * 7 * 7, output_dim),
                                          nn.BatchNorm1d(output_dim, affine=False))
        self.body = nn.Sequential(*[BasicBlockIR(b.in_channel, b.depth, b.stride) for blk in blocks for b in blk])

    def forward(self, x):
        return self.output_layer(self.body(self.input_layer(x)))


class AdaFaceIR(nn.Module):
    """Wrapper matching the CVLface checkpoint layout (`net.*`). Input: RGB, (x/255-0.5)/0.5, 112x112."""

    def __init__(self, num_layers=100):
        super().__init__()
        self.net = Backbone(num_layers)

    def forward(self, x):
        return self.net(x)


def load_adaface_ir101(path: str) -> AdaFaceIR:
    model = AdaFaceIR(100)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    return model.eval()
