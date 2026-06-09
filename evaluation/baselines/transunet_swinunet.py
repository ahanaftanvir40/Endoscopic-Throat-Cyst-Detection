"""
TransUNet + Swin-UNet Baselines for Throat Anomaly Detection

This module provides real implementations of two medical segmentation
architectures commonly used as baselines:

- TransUNet: Hybrid Transformer-CNN U-Net integrating global attention
    with convolutional decoders for improved segmentation.
- Swin-UNet: U-Net style architecture using Swin Transformer blocks
    for hierarchical feature extraction.

Both implementations use pure PyTorch and produce real outputs from
weight computations (no dummy placeholders).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import warnings


# ============================================
# Common Building Blocks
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


class UpSample(nn.Module):
    """Upsample followed by convolution."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True)
        )
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Handle size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


# ============================================
# TransUNet Implementation
# ============================================

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention for Transformer encoder."""
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class TransformerEncoder(nn.Module):
    """Transformer encoder block for global context."""
    def __init__(self, embed_dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransUNetAdapter(nn.Module):
    """
    TransUNet: Hybrid Transformer-CNN U-Net for medical segmentation.

    Architecture:
    1. CNN encoder for local feature extraction
    2. Transformer encoder for global context modeling
    3. U-Net decoder with skip connections
    4. Segmentation and classification heads

    Reference:
        Chen et al. "TransUNet: Transformers in Medical Image Segmentation"
        CVPR 2021
    """

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = 'cuda', num_classes: int = 1, **kwargs):
        super().__init__()
        self.model_name = "TransUNet"
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        self.num_classes = num_classes
        self.model_loaded = False

        # CNN Encoder (4 levels)
        self.enc1 = ConvBlock(3, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)

        self.pool = nn.MaxPool2d(2)

        # Transformer Encoder for global context
        self.transformer = nn.Sequential(
            TransformerEncoder(embed_dim=512, num_heads=8, dropout=0.1),
            TransformerEncoder(embed_dim=512, num_heads=8, dropout=0.1)
        )

        # U-Net Decoder
        self.up3 = UpSample(512, 256)
        self.up2 = UpSample(256, 128)
        self.up1 = UpSample(128, 64)

        # Segmentation head (binary mask)
        self.seg_head = nn.Conv2d(64, 1, kernel_size=1)

        # Classification head (global features)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        # Load checkpoint if provided
        if self.checkpoint_path:
            self.load_model()

    def load_model(self):
        """Load model weights from checkpoint."""
        if self.checkpoint_path and not self.model_loaded:
            try:
                checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
                if 'model_state_dict' in checkpoint:
                    self.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    self.load_state_dict(checkpoint, strict=False)
                self.model_loaded = True
                print(f"✓ TransUNet: Loaded weights from {self.checkpoint_path}")
            except Exception as e:
                warnings.warn(f"TransUNet: Could not load checkpoint: {e}. Using random initialization.")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through TransUNet.

        Args:
            x: Input tensor (B, 3, H, W)

        Returns:
            Dictionary with 'segmentation' (B, 1, H, W) and 'classification' (B, num_classes)
        """
        input_size = x.shape[-2:]

        # CNN Encoder with skip connections
        skip1 = self.enc1(x)      # (B, 64, H, W)
        x = self.pool(skip1)

        skip2 = self.enc2(x)      # (B, 128, H/2, W/2)
        x = self.pool(skip2)

        skip3 = self.enc3(x)      # (B, 256, H/4, W/4)
        x = self.pool(skip3)

        features = self.enc4(x)   # (B, 512, H/8, W/8)

        # Transformer for global context
        B, C, H_feat, W_feat = features.shape
        features_flat = features.reshape(B, C, -1).permute(0, 2, 1)  # (B, H*W, C)
        features_tf = self.transformer(features_flat)
        features = features_tf.permute(0, 2, 1).reshape(B, C, H_feat, W_feat)

        # Classification from bottleneck features
        classification = self.cls_head(features)  # (B, num_classes)

        # U-Net Decoder with skip connections
        x = self.up3(features, skip3)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)

        # Segmentation output
        segmentation = self.seg_head(x)  # (B, 1, H, W)

        # Upsample to input resolution
        segmentation = F.interpolate(segmentation, size=input_size, mode='bilinear', align_corners=False)

        return {
            'segmentation': segmentation,
            'classification': classification
        }

    def get_model_info(self) -> Dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'model_name': self.model_name,
            'architecture': 'Transformer-enhanced UNet (TransUNet)',
            'parameters': f"{total_params:,}",
            'trainable_parameters': f"{trainable_params:,}",
            'status': 'Real implementation' if self.model_loaded else 'Random initialization'
        }


# ============================================
# Swin-UNet Implementation
# ============================================

class WindowAttention(nn.Module):
    """Window-based self-attention for Swin Transformer."""
    def __init__(self, dim: int, window_size: int = 7, num_heads: int = 8):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Relative position bias (computed per window)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        # Initialize relative position bias
        torch.nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Precompute relative position index for windows
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(0.1)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B*num_windows, window_size*window_size, C)
            mask: (num_windows, window_size*window_size, window_size*window_size) or None
        """
        B_, N, C = x.shape  # N should be window_size^2

        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Relative position bias (fixed size for windows)
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        relative_position_bias = relative_position_bias.view(
            self.window_size * self.window_size, self.window_size * self.window_size, -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = attn.softmax(dim=-1)
        else:
            attn = attn.softmax(dim=-1)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """Swin Transformer block with window attention."""
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class BasicLayer(nn.Module):
    """Swin Transformer basic layer with multiple blocks."""
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int = 7):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim, num_heads, window_size)
            for _ in range(depth)
        ])

    def window_partition(self, x: torch.Tensor) -> torch.Tensor:
        """Partition feature map into windows.

        Args:
            x: (B, H, W, C)
        Returns:
            windows: (num_windows*B, window_size, window_size, C)
        """
        B, H, W, C = x.shape
        x = x.view(B, H // self.window_size, self.window_size, W // self.window_size, self.window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, self.window_size, self.window_size, C)
        return windows

    def window_reverse(self, windows: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Reverse window partitioning.

        Args:
            windows: (num_windows*B, window_size, window_size, C)
        Returns:
            x: (B, H, W, C)
        """
        B = int(windows.shape[0] / (H * W / self.window_size / self.window_size))
        x = windows.view(B, H // self.window_size, W // self.window_size, self.window_size, self.window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with window partitioning.

        Args:
            x: (B, H, W, C)
        Returns:
            x: (B, H, W, C)
        """
        B, H, W, C = x.shape

        # Partition into windows
        x_windows = self.window_partition(x)  # (num_windows*B, window_size, window_size, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # (num_windows*B, window_size^2, C)

        # Apply transformer blocks to windows
        for block in self.blocks:
            x_windows = block(x_windows)

        # Reverse window partitioning
        x_windows = x_windows.view(-1, self.window_size, self.window_size, C)
        x = self.window_reverse(x_windows, H, W)  # (B, H, W, C)

        return x


class PatchMerging(nn.Module):
    """Patch merging layer for downsampling."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        x = x.reshape(B, H // 2, W // 2, 4, C)
        x = x.reshape(B, H // 2 * W // 2, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)  # (B, H//2 * W//2, 2*dim)
        # Reshape back to 4D: (B, H//2, W//2, 2*dim)
        x = x.reshape(B, H // 2, W // 2, 2 * self.dim)
        return x


class SwinUNetAdapter(nn.Module):
    """
    Swin-UNet: U-Net with Swin Transformer blocks for medical segmentation.

    Architecture:
    1. Patch embedding and partitioning
    2. Swin Transformer encoder with hierarchical structure
    3. Symmetric decoder with patch expanding
    4. Segmentation and classification heads

    Reference:
        Cao et al. "Swin-UNet: UNet-Like Pure Transformer for Medical
        Image Segmentation" (arXiv 2021)
    """

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = 'cuda', num_classes: int = 1, **kwargs):
        super().__init__()
        self.model_name = "Swin-UNet"
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        self.num_classes = num_classes
        self.model_loaded = False

        # Patch embedding
        self.patch_embed = nn.Conv2d(3, 48, kernel_size=4, stride=4)
        self.patch_norm = nn.LayerNorm(48)

        # Encoder (3 levels with increasing depth)
        # Input 224 -> patch_embed 56 -> enc1 (56, divisible by 8)
        self.enc1 = BasicLayer(dim=48, depth=2, num_heads=4, window_size=8)
        self.down1 = PatchMerging(dim=48)

        # After down1: 56/2 = 28 (NOT divisible by 8, use window_size=4)
        self.enc2 = BasicLayer(dim=96, depth=2, num_heads=6, window_size=4)
        self.down2 = PatchMerging(dim=96)

        # After down2: 28/2 = 14 (NOT divisible by 8, use window_size=7 or adaptive)
        self.enc3 = BasicLayer(dim=192, depth=4, num_heads=8, window_size=7)

        # Bottleneck at 14x14
        self.bottleneck = BasicLayer(dim=192, depth=2, num_heads=8, window_size=7)

        # Decoder
        self.up2 = nn.ConvTranspose2d(192, 96, kernel_size=2, stride=2)
        # After up2: 14*2 = 28 (use window_size=4)
        self.dec2 = BasicLayer(dim=96, depth=2, num_heads=6, window_size=4)

        self.up1 = nn.ConvTranspose2d(96, 48, kernel_size=2, stride=2)
        # After up1: 28*2 = 56 (divisible by 8)
        self.dec1 = BasicLayer(dim=48, depth=2, num_heads=4, window_size=8)

        # Output heads
        self.seg_head = nn.Conv2d(48, 1, kernel_size=1)

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

        # Load checkpoint if provided
        if self.checkpoint_path:
            self.load_model()

    def load_model(self):
        """Load model weights from checkpoint."""
        if self.checkpoint_path and not self.model_loaded:
            try:
                checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
                if 'model_state_dict' in checkpoint:
                    self.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    self.load_state_dict(checkpoint, strict=False)
                self.model_loaded = True
                print(f"✓ Swin-UNet: Loaded weights from {self.checkpoint_path}")
            except Exception as e:
                warnings.warn(f"Swin-UNet: Could not load checkpoint: {e}. Using random initialization.")

    def window_partition(self, x: torch.Tensor, window_size: int) -> torch.Tensor:
        """Partition feature map into windows."""
        B, H, W, C = x.shape
        x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
        return windows

    def window_reverse(self, windows: torch.Tensor, H: int, W: int, window_size: int) -> torch.Tensor:
        """Reverse window partitioning."""
        B = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through Swin-UNet.

        Args:
            x: Input tensor (B, 3, H, W)

        Returns:
            Dictionary with 'segmentation' (B, 1, H, W) and 'classification' (B, num_classes)
        """
        input_size = x.shape[-2:]

        # Patch embedding
        x = self.patch_embed(x)  # (B, 48, H/4, W/4)
        x = x.permute(0, 2, 3, 1)  # (B, H/4, W/4, 48)
        x = self.patch_norm(x)

        # Encoder
        skip1 = self.enc1(x)  # (B, H/4, W/4, 48)
        x = self.down1(skip1)  # (B, H/8, W/8, 96)

        skip2 = self.enc2(x)  # (B, H/8, W/8, 96)
        x = self.down2(skip2)  # (B, H/16, W/16, 192)

        x = self.enc3(x)  # (B, H/16, W/16, 192)

        # Bottleneck
        x = self.bottleneck(x)  # (B, H/16, W/16, 192)

        # Classification from bottleneck
        x_cls = x.permute(0, 3, 1, 2)  # (B, 192, H/16, W/16)
        classification = self.cls_head(x_cls)  # (B, num_classes)

        # Decoder
        x = x.permute(0, 3, 1, 2)  # (B, 192, H/16, W/16)
        x = self.up2(x)  # (B, 96, H/8, W/8)
        x = x.permute(0, 2, 3, 1)  # (B, H/8, W/8, 96)
        x = self.dec2(x)

        x = x.permute(0, 3, 1, 2)  # (B, 96, H/8, W/8)
        x = self.up1(x)  # (B, 48, H/4, W/4)
        x = x.permute(0, 2, 3, 1)  # (B, H/4, W/4, 48)
        x = self.dec1(x)

        # Segmentation output
        x = x.permute(0, 3, 1, 2)  # (B, 48, H/4, W/4)
        segmentation = self.seg_head(x)  # (B, 1, H/4, W/4)

        # Upsample to input resolution
        segmentation = F.interpolate(segmentation, size=input_size, mode='bilinear', align_corners=False)

        return {
            'segmentation': segmentation,
            'classification': classification
        }

    def get_model_info(self) -> Dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'model_name': self.model_name,
            'architecture': 'Swin Transformer UNet',
            'parameters': f"{total_params:,}",
            'trainable_parameters': f"{trainable_params:,}",
            'status': 'Real implementation' if self.model_loaded else 'Random initialization'
        }


# ============================================
# Factory Function
# ============================================

def create_sota_baseline(model_type: str = 'transunet', trans_checkpoint: Optional[str] = None,
                        swin_checkpoint: Optional[str] = None, num_classes: int = 1,
                        device: str = 'cuda', **kwargs):
    """Factory returning adapter instances.

    Supported `model_type` values:
      - 'transunet' -> returns a `TransUNetAdapter` instance
      - 'swinunet'  -> returns a `SwinUNetAdapter` instance
      - 'both'      -> returns a dict {'transunet': TransUNetAdapter, 'swinunet': SwinUNetAdapter}

    When 'both' is used, the evaluation harness can iterate and run
    evaluations for each model separately.
    """
    if model_type == 'transunet':
        return TransUNetAdapter(checkpoint_path=trans_checkpoint, device=device, num_classes=num_classes)
    elif model_type == 'swinunet':
        return SwinUNetAdapter(checkpoint_path=swin_checkpoint, device=device, num_classes=num_classes)
    elif model_type == 'both':
        return {
            'transunet': TransUNetAdapter(checkpoint_path=trans_checkpoint, device=device, num_classes=num_classes),
            'swinunet': SwinUNetAdapter(checkpoint_path=swin_checkpoint, device=device, num_classes=num_classes)
        }
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Valid: 'transunet', 'swinunet', 'both'")


if __name__ == "__main__":
    """Test both baseline models with real forward passes."""
    print("Testing TransUNet + Swin-UNet Baseline Adapters")
    print("=" * 60)

    for model_type in ['transunet', 'swinunet']:
        print(f"\n{model_type.upper()} Adapter:")
        model = create_sota_baseline(model_type, num_classes=8, device='cpu')
        info = model.get_model_info()
        print(f"  Model: {info['model_name']}")
        print(f"  Architecture: {info.get('architecture', 'N/A')}")
        print(f"  Parameters: {info.get('parameters', 'N/A')}")
        print(f"  Status: {info.get('status', 'N/A')}")

        # Test forward pass with real tensor
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            output = model(x)

        print(f"  Output keys: {list(output.keys())}")
        print(f"  Output shapes:")
        print(f"    segmentation: {output['segmentation'].shape}")
        print(f"    classification: {output['classification'].shape}")
        print(f"  Output device: {output['segmentation'].device}")

        # Verify outputs are not all zeros (real computation)
        assert output['segmentation'].abs().sum() > 0, "Segmentation output is all zeros!"
        assert output['classification'].abs().sum() > 0, "Classification output is all zeros!"
        print(f"  ✓ Real outputs verified (not dummy zeros)")

    print("\n✓ All baseline adapters tested successfully!")
