# Full Decoder Architecture for Multi-Task Learning
# Integrates with trained EfficientNet-B0 encoder from multitask_index.py
#
# EfficientNet-B0 outputs 5 feature levels: [16, 24, 40, 112, 320]
# We use the last 4 levels for BiFPN: [24, 40, 112, 320]
# Shapes at input resolution 224x224:
# P2: (B, 24,  56, 56)  - stride 4
# P3: (B, 40,  28, 28)  - stride 8
# P4: (B, 112, 14, 14)  - stride 16
# P5: (B, 320, 7,  7)   - stride 32

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# Depthwise Separable Convolution (Rule A)

class DSConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.act(self.bn(x))


# BiFPN Block (Weighted Feature Fusion, Depthwise)

class BiFPNBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.eps = 1e-4

        self.w1 = nn.Parameter(torch.ones(2, 4))
        self.w2 = nn.Parameter(torch.ones(3, 4))

        self.conv = nn.ModuleList([DSConv(channels, channels) for _ in range(8)])

    def _fusion(self, weights, features):
        w = F.relu(weights)
        w = w / (w.sum(dim=0, keepdim=True) + self.eps)
        return sum(w[i] * features[i] for i in range(len(features)))

    def forward(self, P2, P3, P4, P5):
        # Top-down
        P5_td = P5
        P4_td = self.conv[0](self._fusion(self.w1[:, 0], [P4, F.interpolate(P5_td, scale_factor=2)]))
        P3_td = self.conv[1](self._fusion(self.w1[:, 1], [P3, F.interpolate(P4_td, scale_factor=2)]))
        P2_td = self.conv[2](self._fusion(self.w1[:, 2], [P2, F.interpolate(P3_td, scale_factor=2)]))

        # Bottom-up
        P3_out = self.conv[3](self._fusion(self.w2[:, 0], [P3, P3_td, F.max_pool2d(P2_td, 2)]))
        P4_out = self.conv[4](self._fusion(self.w2[:, 1], [P4, P4_td, F.max_pool2d(P3_out, 2)]))
        P5_out = self.conv[5](self._fusion(self.w2[:, 2], [P5, P5_td, F.max_pool2d(P4_out, 2)]))

        return P2_td, P3_out, P4_out, P5_out


# Projection + BiFPN Stack (2 layers)

class BiFPN(nn.Module):
    def __init__(self, encoder_channels, bifpn_channels=128, num_layers=2):
        super().__init__()

        self.proj = nn.ModuleList([
            nn.Conv2d(c, bifpn_channels, 1) for c in encoder_channels
        ])

        self.layers = nn.ModuleList([
            BiFPNBlock(bifpn_channels) for _ in range(num_layers)
        ])

    def forward(self, features):
        P2, P3, P4, P5 = [
            proj(f) for proj, f in zip(self.proj, features)
        ]

        for layer in self.layers:
            P2, P3, P4, P5 = layer(P2, P3, P4, P5)

        return P2, P3, P4, P5

# Attention Gate (Additive Attention – A5, Attention U-Net)

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Conv2d(F_g, F_int, 1)
        self.W_x = nn.Conv2d(F_l, F_int, 1)
        self.psi = nn.Conv2d(F_int, 1, 1)
        self.act = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, g, x):
        psi = self.act(self.W_g(g) + self.W_x(x))
        psi = self.sigmoid(self.psi(psi))
        return x * psi

# U-Net Decoder (Slim + Attention gated)

class UNetDecoder(nn.Module):
    def __init__(self, channels=128):
        super().__init__()

        self.att4 = AttentionGate(channels, channels, 64)
        self.att3 = AttentionGate(channels, channels, 64)
        self.att2 = AttentionGate(channels, channels, 64)

        self.up4 = DSConv(channels * 2, channels)
        self.up3 = DSConv(channels * 2, channels)
        self.up2 = DSConv(channels * 2, channels)

    def forward(self, bifpn_feats, encoder_feats):
        B2, B3, B4, B5 = bifpn_feats
        P2, P3, P4, P5 = encoder_feats

        x = B5
        x = F.interpolate(x, scale_factor=2)
        x = self.up4(torch.cat([x, self.att4(x, B4)], dim=1))

        x = F.interpolate(x, scale_factor=2)
        x = self.up3(torch.cat([x, self.att3(x, B3)], dim=1))

        x = F.interpolate(x, scale_factor=2)
        x = self.up2(torch.cat([x, self.att2(x, B2)], dim=1))

        return x
# Task Heads

class SegmentationHead(nn.Module):
    """Binary segmentation head (disease region detection)"""
    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, 1)  # Binary mask output

    def forward(self, x):
        return self.conv(x)


class UncertaintyHead(nn.Module):
    """Uncertainty estimation head (per-pixel confidence)"""
    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, 1)  # Single uncertainty map

    def forward(self, x):
        return torch.sigmoid(self.conv(x))


class RationaleHead(nn.Module):
    """Explainability/attention map head (XAI)"""
    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, 1)

    def forward(self, x):
        return torch.sigmoid(self.conv(x))


class ClassificationHead(nn.Module):
    """8-class classification head"""
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        return self.fc(self.pool(x).flatten(1))

# FINAL Hybrid Decoder Module

class BiFPN_UNet_Hybrid(nn.Module):
    """
    Complete decoder architecture matching your workflow diagram:
    - BiFPN for multi-scale feature fusion
    - U-Net decoder with attention-gated skips
    - Multiple task heads (seg, uncertainty, XAI, classification)
    """
    def __init__(self, encoder_channels, num_classes=8, bifpn_channels=128):
        super().__init__()

        self.bifpn = BiFPN(
            encoder_channels=encoder_channels,  # [24, 40, 112, 320]
            bifpn_channels=bifpn_channels,
            num_layers=2
        )

        self.decoder = UNetDecoder(bifpn_channels)

        # Task heads - Fixed to match requirements
        self.seg_head = SegmentationHead(bifpn_channels)  # Binary segmentation
        self.uncert_head = UncertaintyHead(bifpn_channels)  # Uncertainty map
        self.xai_head = RationaleHead(bifpn_channels)  # XAI/attention map
        self.cls_head = ClassificationHead(bifpn_channels, num_classes)  # 8-class classification

    def forward(self, encoder_features):
        """
        Args:
            encoder_features: List of 4 feature maps from encoder [P2, P3, P4, P5]
                             EfficientNet-B0: [24, 40, 112, 320] channels
        Returns:
            Dictionary with all task outputs
        """
        # BiFPN multi-scale fusion
        bifpn_feats = self.bifpn(encoder_features)

        # Classification from highest-level features
        cls_logits = self.cls_head(bifpn_feats[-1])

        # U-Net decoder with attention-gated skips
        dec_feat = self.decoder(bifpn_feats, encoder_features)

        # All task heads
        return {
            "classification": cls_logits,
            "segmentation": self.seg_head(dec_feat),
            "uncertainty": self.uncert_head(dec_feat),
            "rationale": self.xai_head(dec_feat)
        }


# ============================================================================
# Complete Model: Encoder + Decoder
# ============================================================================

class FullMultiTaskModel(nn.Module):
    """
    Complete model integrating trained encoder with advanced decoder.
    Matches your workflow diagram exactly.
    """
    def __init__(self, num_classes=8, encoder_checkpoint=None, freeze_encoder=True):
        super().__init__()
        
        # Initialize encoder (EfficientNet-B0)
        self.encoder = timm.create_model('efficientnet_b0', pretrained=True, features_only=True)
        # EfficientNet-B0 outputs: [16, 24, 40, 112, 320]
        
        # Load trained encoder weights if provided
        if encoder_checkpoint:
            self._load_encoder_weights(encoder_checkpoint)
            print(f"✓ Loaded trained encoder from checkpoint")
        
        # Freeze encoder if specified (for decoder-only training)
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            print("✓ Encoder frozen (decoder-only training)")
        
        # Advanced decoder (BiFPN + U-Net + Multi-heads)
        # Use last 4 feature levels: [24, 40, 112, 320]
        self.decoder = BiFPN_UNet_Hybrid(
            encoder_channels=[24, 40, 112, 320],
            num_classes=num_classes,
            bifpn_channels=128
        )
    
    def _load_encoder_weights(self, checkpoint_path):
        """Load encoder weights from trained multitask model"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Extract encoder state dict
        encoder_state = {}
        for key, value in checkpoint['student_state_dict'].items():
            if key.startswith('encoder.'):
                # Remove 'encoder.' prefix to match current encoder
                new_key = key.replace('encoder.', '')
                encoder_state[new_key] = value
        
        # Load encoder weights
        missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
        if missing:
            print(f"  Missing keys: {missing}")
        if unexpected:
            print(f"  Unexpected keys: {unexpected}")
    
    def forward(self, x):
        """
        Forward pass through complete model.
        
        Args:
            x: Input image (B, 3, H, W)
        
        Returns:
            Dictionary with all task outputs
        """
        # Extract features (5 levels)
        features = self.encoder(x)
        # features: [P1, P2, P3, P4, P5] with channels [16, 24, 40, 112, 320]
        
        # Use last 4 levels for decoder
        decoder_features = features[1:]  # [P2, P3, P4, P5] = [24, 40, 112, 320]
        
        # Decoder forward
        outputs = self.decoder(decoder_features)
        
        # Upsample spatial outputs to input resolution
        H, W = x.shape[2:]
        outputs['segmentation'] = F.interpolate(outputs['segmentation'], size=(H, W), 
                                                mode='bilinear', align_corners=False)
        outputs['uncertainty'] = F.interpolate(outputs['uncertainty'], size=(H, W),
                                              mode='bilinear', align_corners=False)
        outputs['rationale'] = F.interpolate(outputs['rationale'], size=(H, W),
                                            mode='bilinear', align_corners=False)
        
        return outputs
