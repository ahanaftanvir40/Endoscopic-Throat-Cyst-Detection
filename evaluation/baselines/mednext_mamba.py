"""
UNetR++ Baseline for Throat Anomaly Detection

Hybrid architecture combining:
- Multi-scale CNN encoder
- UNet 3++ nested dense skip decoder (UNetR++ decoding pathway)
- Joint classification and binary segmentation heads

Replaces the previous MedNeXt-S + Mamba baseline while preserving the
same external API (factory function, output dict keys, training hooks).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


# ============================================
# Building blocks
# ============================================

class ConvBlock(nn.Module):
    """Two 3x3 convolutions with batch norm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResizeConv(nn.Module):
    """Project channels then resize to a target spatial size."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor, size) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.conv(x)


# ============================================
# UNetR++ (UNet 3++ nested decoder)
# ============================================

class UNetRPlusPlus(nn.Module):
    """
    UNetR++ baseline for throat anomaly detection.

    Architecture:
    1. CNN encoder (5 scales)
    2. Nested UNet 3++ decoder with dense skip connections
    3. Classification head (global pooling on bottleneck)
    4. Segmentation head (full-resolution logits)
    """

    def __init__(self, num_classes: int = 8, in_channels: int = 3, filters=None):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128, 256, 512]

        f = filters
        cat_channels = f[0]
        cat_blocks = 5
        up_channels = cat_channels * cat_blocks

        # ----- Encoder -----
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv0_0 = ConvBlock(in_channels, f[0])
        self.conv1_0 = ConvBlock(f[0], f[1])
        self.conv2_0 = ConvBlock(f[1], f[2])
        self.conv3_0 = ConvBlock(f[2], f[3])
        self.conv4_0 = ConvBlock(f[3], f[4])

        # ----- Nested decoder (UNet 3++) -----
        self.resize_4_3 = ResizeConv(f[4], f[3])
        self.conv4_3 = ConvBlock(f[3] + f[3], f[3])

        self.resize_3_2 = ResizeConv(f[3], f[2])
        self.resize_4_2 = ResizeConv(f[3], f[2])
        self.conv3_2 = ConvBlock(f[2] + f[2] + f[2], f[2])

        self.resize_2_1 = ResizeConv(f[2], f[1])
        self.resize_3_1 = ResizeConv(f[2], f[1])
        self.resize_4_1 = ResizeConv(f[3], f[1])
        self.conv2_1 = ConvBlock(f[1] + f[1] + f[1] + f[1], f[1])

        self.resize_1_0 = ResizeConv(f[1], f[0])
        self.resize_2_0 = ResizeConv(f[1], f[0])
        self.resize_3_0 = ResizeConv(f[2], f[0])
        self.resize_4_0 = ResizeConv(f[3], f[0])
        self.conv1_0_out = ConvBlock(f[0] + f[0] + f[0] + f[0] + f[0], f[0])

        self.final = nn.Conv2d(f[0], cat_channels, kernel_size=1, bias=False)
        self.final_norm = nn.BatchNorm2d(cat_channels)
        self.final_relu = nn.ReLU(inplace=True)
        self.seg_logits = nn.Conv2d(up_channels, 1, kernel_size=3, padding=1)

        # ----- Classification head -----
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(f[4], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )

        self.model_name = "UNetR++"
        self.num_parameters = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size = x.shape[-2:]

        # Encoder
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))

        size_3 = x3_0.shape[-2:]
        size_2 = x2_0.shape[-2:]
        size_1 = x1_0.shape[-2:]
        size_0 = x0_0.shape[-2:]

        # Nested decoder (dense skips resized to target scale)
        x4_3 = self.conv4_3(torch.cat([x3_0, self.resize_4_3(x4_0, size_3)], dim=1))

        x3_2 = self.conv3_2(torch.cat([
            x2_0,
            self.resize_3_2(x3_0, size_2),
            self.resize_4_2(x4_3, size_2),
        ], dim=1))

        x2_1 = self.conv2_1(torch.cat([
            x1_0,
            self.resize_2_1(x2_0, size_1),
            self.resize_3_1(x3_2, size_1),
            self.resize_4_1(x4_3, size_1),
        ], dim=1))

        x1_0_out = self.conv1_0_out(torch.cat([
            x0_0,
            self.resize_1_0(x1_0, size_0),
            self.resize_2_0(x2_1, size_0),
            self.resize_3_0(x3_2, size_0),
            self.resize_4_0(x4_3, size_0),
        ], dim=1))

        dense_features = self.final_relu(self.final_norm(self.final(x1_0_out)))
        seg_features = torch.cat([
            dense_features,
            self.resize_1_0(x1_0, size_0),
            self.resize_2_0(x2_1, size_0),
            self.resize_3_0(x3_2, size_0),
            self.resize_4_0(x4_3, size_0),
        ], dim=1)

        seg_out = self.seg_logits(seg_features)
        if seg_out.shape[-2:] != input_size:
            seg_out = F.interpolate(seg_out, size=input_size, mode="bilinear", align_corners=False)

        logits = self.classifier(x4_0)

        return {
            "classification": logits,
            "segmentation": seg_out,
        }

    def get_model_info(self) -> Dict[str, object]:
        """Get model information for reporting."""
        return {
            "model_name": self.model_name,
            "num_parameters": self.num_parameters,
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "model_size_mb": self.num_parameters * 4 / (1024 * 1024),
            "architecture": "CNN encoder + UNet 3++ nested decoder (UNetR++)",
            "tasks": ["classification", "segmentation"],
            "key_features": [
                "Nested dense skip connections (UNet 3++)",
                "Multi-scale feature fusion",
                "Joint classification and segmentation",
                "Efficient CNN encoder",
            ],
            "input_size": "224x224x3",
            "output_classification": "8 classes",
            "output_segmentation": "Binary mask (logits)",
        }


# Backward-compatible aliases for existing training / evaluation scripts
MedNeXtMamba = UNetRPlusPlus


def create_mednext_mamba_baseline(**kwargs) -> UNetRPlusPlus:
    """Factory function used by train_mednext_mamba.py and run_evaluation.py."""
    return UNetRPlusPlus(**kwargs)


if __name__ == "__main__":
    print("Testing UNetR++ Baseline")
    print("=" * 50)

    model = create_mednext_mamba_baseline()
    info = model.get_model_info()

    print(f"   Model: {info['model_name']}")
    print(f"   Parameters: {info['num_parameters']:,}")
    print(f"   Size: {info['model_size_mb']:.2f} MB")
    print(f"   Architecture: {info['architecture']}")

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        output = model(x)

    print(f"   Input shape: {x.shape}")
    print(f"   Classification output: {output['classification'].shape}")
    print(f"   Segmentation output: {output['segmentation'].shape}")
    print("\n✓ UNetR++ baseline model created successfully!")
