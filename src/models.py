import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Identity() if stride == 1 and in_channels == out_channels else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        residual = self.skip(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + residual)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((x, skip), dim=1))


class UNetDepth(nn.Module):
    """U-Net baseline for metric depth regression."""
    def __init__(self, min_depth=0.1, max_depth=10.0, base=16):
        super().__init__()
        self.min_depth, self.max_depth = min_depth, max_depth
        self.pool = nn.MaxPool2d(2)
        self.e1 = ConvBlock(3, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.e4 = ConvBlock(base * 4, base * 8)
        self.mid = ConvBlock(base * 8, base * 12)
        self.d4 = DecoderBlock(base * 12, base * 8, base * 8)
        self.d3 = DecoderBlock(base * 8, base * 4, base * 4)
        self.d2 = DecoderBlock(base * 4, base * 2, base * 2)
        self.d1 = DecoderBlock(base * 2, base, base)
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -1.0)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        z = self.mid(self.pool(s4))
        z = self.d4(z, s4)
        z = self.d3(z, s3)
        z = self.d2(z, s2)
        z = self.d1(z, s1)
        return self.min_depth + torch.sigmoid(self.head(z)) * (self.max_depth - self.min_depth)


class ResUNetDepth(nn.Module):
    """Compact ResNet-18-style encoder with a U-Net skip decoder.

    Four residual stages use [2, 2, 2, 2] basic blocks. The encoder is trained
    from scratch, so this project does not depend on downloading pretrained weights.
    """
    def __init__(self, min_depth=0.1, max_depth=10.0, width=16):
        super().__init__()
        self.min_depth, self.max_depth = min_depth, max_depth
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(width, width, 2, 1)
        self.layer2 = self._make_layer(width, width * 2, 2, 2)
        self.layer3 = self._make_layer(width * 2, width * 4, 2, 2)
        self.layer4 = self._make_layer(width * 4, width * 8, 2, 2)
        self.dec3 = DecoderBlock(width * 8, width * 4, width * 4)
        self.dec2 = DecoderBlock(width * 4, width * 2, width * 2)
        self.dec1 = DecoderBlock(width * 2, width, width)
        self.dec0 = DecoderBlock(width, width, width)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.head.bias, -1.0)

    @staticmethod
    def _make_layer(in_channels, out_channels, blocks, stride):
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        layers.extend(ResidualBlock(out_channels, out_channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(s0)
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        z = self.layer4(s3)
        z = self.dec3(z, s3)
        z = self.dec2(z, s2)
        z = self.dec1(z, s1)
        z = self.dec0(z, s0)
        return self.min_depth + torch.sigmoid(self.head(z)) * (self.max_depth - self.min_depth)


def build_model(name, min_depth=0.1, max_depth=10.0):
    if name == "unet":
        return UNetDepth(min_depth, max_depth)
    if name == "resunet":
        return ResUNetDepth(min_depth, max_depth)
    raise ValueError(f"Unsupported model: {name}")
