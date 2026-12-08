import torch
import torch.nn as nn
from torchvision.models import resnet50


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x):
        avg = self.mlp(nn.functional.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(nn.functional.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True).values
        attention = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attention


class MultiScaleResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        branch_channels = out_channels // 3
        c1 = branch_channels
        c2 = branch_channels
        c3 = out_channels - c1 - c2

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, c1, 3, stride, 1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, c2, 5, stride, 2, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )
        self.branch_dilated = nn.Sequential(
            nn.Conv2d(
                in_channels, c3, 3, stride, padding=2,
                dilation=2, bias=False
            ),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.channel_attention = ChannelAttention(out_channels)
        self.spatial_attention = SpatialAttention()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1,
                    stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        multi = torch.cat(
            [
                self.branch3(x),
                self.branch5(x),
                self.branch_dilated(x),
            ],
            dim=1,
        )
        multi = self.fuse(multi)
        multi = self.channel_attention(multi)
        multi = self.spatial_attention(multi)
        return self.relu(multi + self.shortcut(x))


class RetinalResNetMA(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage1 = nn.Sequential(
            MultiScaleResidualBlock(32, 64),
            MultiScaleResidualBlock(64, 64),
        )
        self.stage2 = nn.Sequential(
            MultiScaleResidualBlock(64, 128, stride=2),
            MultiScaleResidualBlock(128, 128),
        )
        self.stage3 = nn.Sequential(
            MultiScaleResidualBlock(128, 256, stride=2),
            MultiScaleResidualBlock(256, 256),
        )
        self.stage4 = nn.Sequential(
            MultiScaleResidualBlock(256, 512, stride=2),
            MultiScaleResidualBlock(512, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x, return_features=False):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        features = torch.flatten(self.pool(x), 1)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits


def build_resnet50(num_classes=10, pretrained=False):
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
