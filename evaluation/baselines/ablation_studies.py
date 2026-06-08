"""
Ablation Studies for Throat Anomaly Detection Model

Controlled comparisons to understand the contribution of each component:
1. Encoder only (no decoder)
2. Encoder + simple decoder (3 conv layers)
3. Full pipeline without knowledge distillation
4. Full pipeline without multi-task learning

These ablations help identify which components contribute most to performance.
"""

import torch
import torch.nn as nn
import sys
import os

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../../KD_Train'))

from Decoder.decoder import (
    FullMultiTaskModel,
    UNetDecoder,
    SegmentationHead,
    UncertaintyHead,
    RationaleHead,
    ClassificationHead
)


class AblationEncoderOnly(nn.Module):
    """
    Ablation 1: Encoder Only

    Tests performance of the EfficientNet-B0 encoder alone without any decoder.
    This represents the baseline performance before adding advanced decoder components.
    """

    def __init__(self, encoder_checkpoint: str, num_classes: int = 8, freeze_encoder: bool = True):
        super().__init__()

        # Load EfficientNet-B0 encoder
        try:
            from KD_Train.multitask_index import MultiTaskStudent
            temp_model = MultiTaskStudent(num_classes=num_classes)

            # Load checkpoint
            checkpoint = torch.load(encoder_checkpoint, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                temp_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                temp_model.load_state_dict(checkpoint)

            # Extract encoder
            self.encoder = temp_model.encoder

        except Exception as e:
            # Fallback: create simple encoder
            print(f"Warning: Could not load encoder from checkpoint: {e}")
            print("Using fallback EfficientNet-B0 encoder")
            from timm import create_model
            self.encoder = create_model('tf_efficientnet_b0', pretrained=True, num_classes=0)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Simple classification head
        self.classifier = nn.Linear(1280, num_classes)  # EfficientNet-B0 outputs 1280 features

        self.model_name = "Encoder Only (Ablation 1)"
        self.num_parameters = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        """Forward pass - classification only."""
        features = self.encoder(x)
        logits = self.classifier(features)

        return {
            'classification': logits,
            'logits': logits
        }


class AblationSimpleDecoder(nn.Module):
    """
    Ablation 2: Encoder + Simple Decoder

    Tests performance with a basic 3-layer convolutional decoder instead of
    the advanced BiFPN + U-Net + Attention architecture.
    """

    def __init__(self, encoder_checkpoint: str, num_classes: int = 8, freeze_encoder: bool = True):
        super().__init__()

        # Load encoder — always use features_only to get spatial feature maps
        try:
            from KD_Train.multitask_index import MultiTaskStudent
            temp_model = MultiTaskStudent(num_classes=num_classes)

            checkpoint = torch.load(encoder_checkpoint, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                temp_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                temp_model.load_state_dict(checkpoint)

            self.encoder = temp_model.encoder
            self._encoder_type = 'multitask'

        except Exception as e:
            print(f"Warning: Could not load encoder from checkpoint: {e}")
            print("Using fallback EfficientNet-B0 encoder (features_only)")
            import timm
            self.encoder = timm.create_model(
                'efficientnet_b0', pretrained=True, features_only=True
            )
            self._encoder_type = 'features_only'

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Determine encoder output channels
        # features_only EfficientNet-B0 last stage: 320 channels at stride 32
        # If encoder returns list, take last element (320 ch, 7×7 spatial for 224 input)
        enc_out_ch = 320

        # Simple 3-layer decoder (no BiFPN, no U-Net, no attention)
        self.decoder = nn.Sequential(
            nn.Conv2d(enc_out_ch, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        )

        # Simple segmentation head
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # Classification head
        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )

        self.model_name = "Encoder + Simple Decoder (Ablation 2)"
        self.num_parameters = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        """Forward pass with simple decoder."""
        features = self.encoder(x)

        # Extract highest-level spatial features
        if isinstance(features, (list, tuple)):
            features = features[-1]  # last feature map: (B, 320, 7, 7)
        elif features.dim() == 2:
            # Pooled 1D features — reshape to spatial
            features = features.unsqueeze(-1).unsqueeze(-1)

        # Decode
        decoded = self.decoder(features)

        # Segmentation — upsample to input resolution
        seg_output = self.segmentation_head(decoded)
        seg_output = nn.functional.interpolate(
            seg_output, size=x.shape[-2:], mode='bilinear', align_corners=False
        )

        # Classification
        cls_output = self.classification_head(decoded)

        return {
            'classification': cls_output,
            'segmentation': seg_output
        }


class AblationNoMultiTask(nn.Module):
    """
    Ablation 3: Full Pipeline without Multi-Task Learning

    Tests the architecture when trained for segmentation only,
    removing the classification, uncertainty, and XAI heads.
    """

    def __init__(self, encoder_checkpoint: str, num_classes: int = 8, freeze_encoder: bool = True):
        super().__init__()

        # Load full pipeline architecture
        try:
            full_model = FullMultiTaskModel(
                encoder_checkpoint=encoder_checkpoint,
                num_classes=num_classes,
                freeze_encoder=freeze_encoder
            )

            # Extract encoder and decoder components
            self.encoder = full_model.encoder
            self.bifpn_unet = full_model.decoder  # BiFPN_UNet_Hybrid

            # Extract segmentation head from the hybrid decoder
            self.segmentation_head = self.bifpn_unet.seg_head

        except Exception as e:
            print(f"Warning: Could not load full pipeline: {e}")
            raise

        self.model_name = "Segmentation Only (Ablation 3)"
        self.num_parameters = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        """Forward pass - segmentation only."""
        # Encoder — returns 5 feature levels
        features = self.encoder(x)
        decoder_features = features[1:]  # [P2, P3, P4, P5]

        # BiFPN fusion
        bifpn_feats = self.bifpn_unet.bifpn(decoder_features)

        # U-Net decoder with attention-gated skips
        dec_feat = self.bifpn_unet.decoder(bifpn_feats, decoder_features)

        # Segmentation only
        seg_output = self.segmentation_head(dec_feat)

        # Upsample to input resolution
        H, W = x.shape[2:]
        seg_output = nn.functional.interpolate(
            seg_output, size=(H, W), mode='bilinear', align_corners=False
        )

        return {
            'segmentation': seg_output
        }


class AblationNoKnowledgeDistillation(nn.Module):
    """
    Ablation 4: Full Pipeline without Knowledge Distillation

    Tests the architecture when using a randomly initialized encoder
    instead of the knowledge-distilled encoder from 3 teachers.
    """

    def __init__(self, num_classes: int = 8, freeze_encoder: bool = True):
        super().__init__()

        # Use pretrained EfficientNet-B0 from ImageNet (not distilled)
        # Must use features_only=True to match FullMultiTaskModel's encoder format
        import timm
        self.encoder = timm.create_model('efficientnet_b0', pretrained=True, features_only=True)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Use the same decoder architecture as full pipeline
        try:
            # Create a temporary full model to extract decoder architecture
            temp_checkpoint = 'KD_Train/checkpoints_multitask/best_multitask_student.pth'
            if os.path.exists(temp_checkpoint):
                temp_model = FullMultiTaskModel(
                    encoder_checkpoint=temp_checkpoint,
                    num_classes=num_classes,
                    freeze_encoder=False  # We'll replace encoder
                )
                # decoder is BiFPN_UNet_Hybrid which contains task heads
                self.bifpn_unet = temp_model.decoder
            else:
                raise FileNotFoundError("No checkpoint found")

        except Exception as e:
            print(f"Warning: Could not load decoder architecture: {e}")
            raise

        self.model_name = "No Knowledge Distillation (Ablation 4)"
        self.num_parameters = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        """Forward pass with ImageNet-pretrained encoder."""
        # Encoder (ImageNet pretrained, not distilled)
        # timm features_only encoder returns list of feature maps
        features = self.encoder(x)

        # Use last 4 levels for decoder (same as FullMultiTaskModel)
        if isinstance(features, (list, tuple)):
            decoder_features = features[1:]  # [P2, P3, P4, P5]
        else:
            # Fallback: if encoder returns single tensor, reshape
            decoder_features = [features]

        # Full hybrid decoder (BiFPN + UNet + all heads)
        outputs = self.bifpn_unet(decoder_features)

        # Upsample spatial outputs to input resolution
        H, W = x.shape[2:]
        outputs['segmentation'] = nn.functional.interpolate(
            outputs['segmentation'], size=(H, W), mode='bilinear', align_corners=False
        )
        outputs['uncertainty'] = nn.functional.interpolate(
            outputs['uncertainty'], size=(H, W), mode='bilinear', align_corners=False
        )
        outputs['rationale'] = nn.functional.interpolate(
            outputs['rationale'], size=(H, W), mode='bilinear', align_corners=False
        )

        return outputs


# ============================================
# Ablation Study Factory
# ============================================

def create_ablation_model(
    ablation_type: str,
    encoder_checkpoint: str = 'KD_Train/checkpoints_multitask/best_multitask_student.pth',
    num_classes: int = 8,
    freeze_encoder: bool = True
) -> nn.Module:
    """
    Factory function to create ablation study models.

    Args:
        ablation_type: Type of ablation ('encoder_only', 'simple_decoder', 'no_multitask', 'no_kd')
        encoder_checkpoint: Path to encoder checkpoint
        num_classes: Number of classes
        freeze_encoder: Whether to freeze encoder weights

    Returns:
        Ablation model
    """
    ablations = {
        'encoder_only': AblationEncoderOnly,
        'simple_decoder': AblationSimpleDecoder,
        'no_multitask': AblationNoMultiTask,
        'no_kd': AblationNoKnowledgeDistillation
    }

    if ablation_type not in ablations:
        raise ValueError(f"Unknown ablation type: {ablation_type}. Choose from {list(ablations.keys())}")

    model_class = ablations[ablation_type]

    # Handle special case for no_kd (doesn't need encoder checkpoint)
    if ablation_type == 'no_kd':
        return model_class(num_classes=num_classes, freeze_encoder=freeze_encoder)
    else:
        return model_class(
            encoder_checkpoint=encoder_checkpoint,
            num_classes=num_classes,
            freeze_encoder=freeze_encoder
        )


def get_all_ablation_models(encoder_checkpoint: str = None, num_classes: int = 8) -> dict:
    """
    Get all ablation models for comprehensive comparison.

    Args:
        encoder_checkpoint: Path to encoder checkpoint
        num_classes: Number of classes

    Returns:
        Dictionary of all ablation models
    """
    if encoder_checkpoint is None:
        encoder_checkpoint = 'KD_Train/checkpoints_multitask/best_multitask_student.pth'

    ablations = {}

    # Create all ablation models
    for ablation_type in ['encoder_only', 'simple_decoder', 'no_multitask', 'no_kd']:
        try:
            model = create_ablation_model(
                ablation_type=ablation_type,
                encoder_checkpoint=encoder_checkpoint,
                num_classes=num_classes
            )
            ablations[ablation_type] = model
        except Exception as e:
            print(f"Warning: Could not create {ablation_type}: {e}")

    return ablations


if __name__ == "__main__":
    """Test ablation model creation."""
    import torch

    print("Testing Ablation Study Models")
    print("=" * 50)

    # Try to create each ablation model
    ablation_types = ['encoder_only', 'simple_decoder', 'no_multitask', 'no_kd']

    for ablation_type in ablation_types:
        print(f"\n{ablation_type.upper()}:")
        try:
            model = create_ablation_model(ablation_type)
            print(f"  ✓ Created: {model.model_name}")
            print(f"  Parameters: {model.num_parameters:,}")

            # Test forward pass
            x = torch.randn(1, 3, 256, 256)
            with torch.no_grad():
                output = model(x)
            print(f"  Output keys: {list(output.keys())}")

        except Exception as e:
            print(f"  ✗ Failed: {e}")

    print("\n✓ Ablation study models tested!")
