"""The stride 4/8/16 stages of ConvNeXt V2 Atto for ROI features."""
import torch
from torch import nn


CHANNELS = (40, 80, 160)
DEPTHS = (2, 2, 6)


class ChannelNorm(nn.LayerNorm):
    def forward(self, image):
        return super().forward(image.movedim(1, -1)).movedim(-1, 1)


class GlobalResponseNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, features):
        magnitude = torch.linalg.vector_norm(features, dim=(1, 2), keepdim=True)
        relative = magnitude / (magnitude.mean(dim=-1, keepdim=True) + 1e-6)
        return features + self.gamma * features * relative + self.beta


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = 4 * channels
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(hidden)
        self.pwconv2 = nn.Linear(hidden, channels)

    def forward(self, image):
        x = self.dwconv(image).movedim(1, -1)
        x = self.pwconv1(self.norm(x))
        x = self.pwconv2(self.grn(self.act(x)))
        return image + x.movedim(-1, 1)


class ConvNeXtV2Atto(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, CHANNELS[0], 4, stride=4), ChannelNorm(CHANNELS[0], eps=1e-6)),
            *(nn.Sequential(ChannelNorm(src, eps=1e-6), nn.Conv2d(src, dst, 2, stride=2))
              for src, dst in zip(CHANNELS, CHANNELS[1:])),
        ])
        self.stages = nn.ModuleList([
            nn.Sequential(*(Block(channels) for _ in range(depth)))
            for channels, depth in zip(CHANNELS, DEPTHS)
        ])
        if weights is not None:
            checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
            state = checkpoint['model']
            self.load_state_dict({key: state[key] for key in self.state_dict()}, strict=True)
