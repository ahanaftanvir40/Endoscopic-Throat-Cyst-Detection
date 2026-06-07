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

        # Load encoder (same as Ablation 1)
        try:
            from KD_Train.multitask_index import MultiTaskStudent
            temp_model = MultiTaskStudent(num_classes=num_classes)

            checkpoint = torch.load(encoder_checkpoint, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                temp_model.load_state_dict(checkpoint['model_state_dict'])
            else:
                temp_model.load_state_dict(checkpoint)

            self.encoder = temp_model.encoder

        except Exception as e:
            print(f"Warning: Could not load encoder from checkpoint: {e}")
            from timm import create_model
            self.encoder = create_model('tf_efficientnet_b0', pretrained=True, num_classes=0)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Simple 3-layer decoder (no BiFPN, no U-Net, no attention)
        self.decoder = nn.Sequential(
            nn.Conv2d(1280, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        )

        # Simple segmentation head
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # Classification head
        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

        self.model_name = "Encoder + Simple Decoder (Ablation 2)"
        self.num_parameters = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        """Forward pass with simple decoder."""
        features = self.encoder(x)

        # Decode
        decoded = self.decoder(features)

        # Segmentation
        seg_output = self.segmentation_head(decoded)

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

            # Extract encoder and decoder
            self.encoder = full_model.encoder
            self.decoder = full_model.decoder

            # Remove all heads except segmentation
            self.segmentation_head = full_model.seg_head

        except Exception as e:
            print(f"Warning: Could not load full pipeline: {e}")
            raise

        self.model_name = "Segmentation Only (Ablation 3)"
        self.num_parameters = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        """Forward pass - segmentation only."""
        # Encoder
        features = self.encoder(x)

        # Decoder
        decoded_features = self.decoder(features)

        # Segmentation only
        seg_output = self.segmentation_head(decoded_features)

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
        from timm import create_model
        self.encoder = create_model('tf_efficientnet_b0', pretrained=True, num_classes=0)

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
                self.decoder = temp_model.decoder
                self.seg_head = temp_model.seg_head
                self.cls_head = temp_model.cls_head
                self.uncert_head = temp_model.uncert_head
                self.rationale_head = temp_model.rationale_head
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
        features = self.encoder(x)

        # Decoder
        decoded_features = self.decoder(features)

        # All task heads
        seg_output = self.seg_head(decoded_features)
        cls_output = self.cls_head(decoded_features)
        uncert_output = self.uncert_head(decoded_features)
        rationale_output = self.rationale_head(decoded_features)

        return {
            'classification': cls_output,
            'segmentation': seg_output,
            'uncertainty': uncert_output,
            'rationale': rationale_output
        }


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
