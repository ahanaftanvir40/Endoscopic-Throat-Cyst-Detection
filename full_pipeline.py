"""
Full Multi-Task Training Pipeline
==================================
Combines trained encoder with advanced decoder architecture.

Architecture:
- Encoder: EfficientNet-B0 (pre-trained with KD from 3 teachers)
- Decoder: BiFPN + U-Net with attention-gated skips
- Tasks: Classification (8 classes) + Binary Segmentation + Uncertainty + XAI

Training Strategy:
1. Stage 1: Freeze encoder, train decoder only
2. Stage 2 (optional): Fine-tune entire model end-to-end
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm
import sys

# Import decoder architecture
sys.path.append('Decoder')
from decoder import FullMultiTaskModel

# Import dataset from KD_Train
sys.path.append('KD_Train')
from multitask_index import MultiTaskThroatDataset


# ============================================================================
# Loss Functions
# ============================================================================

def dice_loss(pred, target, smooth=1e-5):
    """Dice loss for binary segmentation."""
    pred = torch.sigmoid(pred)
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice


def uncertainty_loss(uncertainty_map, seg_pred, seg_target):
    """
    Uncertainty should be high where prediction is wrong.
    Low uncertainty where prediction is correct.
    """
    seg_pred = torch.sigmoid(seg_pred)
    error = torch.abs(seg_pred - seg_target)
    
    # Uncertainty should correlate with error
    loss = F.mse_loss(uncertainty_map, error)
    return loss


def rationale_loss(rationale_map, seg_target):
    """
    Rationale/XAI map should highlight disease regions.
    Should correlate with ground truth mask.
    """
    # Rationale should be high in disease regions
    loss = F.binary_cross_entropy(rationale_map, seg_target)
    return loss


# ============================================================================
# Training Function
# ============================================================================

def train_epoch(model, dataloader, optimizer, device, epoch, config):
    """Train for one epoch."""
    model.train()
    
    metrics = {
        'total_loss': 0,
        'cls_loss': 0,
        'seg_loss': 0,
        'uncert_loss': 0,
        'xai_loss': 0,
        'cls_correct': 0,
        'total': 0,
        'seg_dice': 0
    }
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for images, masks, labels in pbar:
        images = images.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        
        # Classification loss
        cls_loss = F.cross_entropy(outputs['classification'], labels)
        
        # Segmentation loss (Dice + BCE)
        seg_bce = F.binary_cross_entropy_with_logits(outputs['segmentation'], masks)
        seg_dice = dice_loss(outputs['segmentation'], masks)
        seg_loss = seg_bce + seg_dice
        
        # Uncertainty loss
        uncert_loss = uncertainty_loss(
            outputs['uncertainty'],
            outputs['segmentation'],
            masks
        )
        
        # XAI/Rationale loss
        xai_loss = rationale_loss(outputs['rationale'], masks)
        
        # Combined loss with weights
        total_loss = (
            config['alpha_cls'] * cls_loss +
            config['alpha_seg'] * seg_loss +
            config['alpha_uncert'] * uncert_loss +
            config['alpha_xai'] * xai_loss
        )
        
        # Backward pass
        total_loss.backward()
        optimizer.step()
        
        # Metrics
        metrics['total_loss'] += total_loss.item()
        metrics['cls_loss'] += cls_loss.item()
        metrics['seg_loss'] += seg_loss.item()
        metrics['uncert_loss'] += uncert_loss.item()
        metrics['xai_loss'] += xai_loss.item()
        
        # Classification accuracy
        _, predicted = outputs['classification'].max(1)
        metrics['cls_correct'] += predicted.eq(labels).sum().item()
        metrics['total'] += labels.size(0)
        
        # Segmentation Dice
        with torch.no_grad():
            pred_mask = torch.sigmoid(outputs['segmentation']) > 0.5
            intersection = (pred_mask * masks).sum()
            union = pred_mask.sum() + masks.sum()
            dice = (2. * intersection + 1e-5) / (union + 1e-5)
            metrics['seg_dice'] += dice.item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{total_loss.item():.4f}",
            'cls_acc': f"{100. * metrics['cls_correct'] / metrics['total']:.1f}%",
            'dice': f"{dice.item():.3f}"
        })
    
    # Average metrics
    num_batches = len(dataloader)
    return {
        'loss': metrics['total_loss'] / num_batches,
        'cls_loss': metrics['cls_loss'] / num_batches,
        'seg_loss': metrics['seg_loss'] / num_batches,
        'uncert_loss': metrics['uncert_loss'] / num_batches,
        'xai_loss': metrics['xai_loss'] / num_batches,
        'cls_accuracy': 100. * metrics['cls_correct'] / metrics['total'],
        'seg_dice': metrics['seg_dice'] / num_batches
    }


def validate_epoch(model, dataloader, device, epoch, phase='Val'):
    """Validate for one epoch."""
    model.eval()
    
    metrics = {
        'cls_loss': 0,
        'seg_loss': 0,
        'cls_correct': 0,
        'total': 0,
        'seg_dice': 0
    }
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [{phase}]")
    
    with torch.no_grad():
        for images, masks, labels in pbar:
            images = images.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Classification loss & accuracy
            cls_loss = F.cross_entropy(outputs['classification'], labels)
            metrics['cls_loss'] += cls_loss.item()
            
            _, predicted = outputs['classification'].max(1)
            metrics['cls_correct'] += predicted.eq(labels).sum().item()
            metrics['total'] += labels.size(0)
            
            # Segmentation loss & Dice
            seg_bce = F.binary_cross_entropy_with_logits(outputs['segmentation'], masks)
            seg_dice = dice_loss(outputs['segmentation'], masks)
            seg_loss = seg_bce + seg_dice
            metrics['seg_loss'] += seg_loss.item()
            
            # Dice score
            pred_mask = torch.sigmoid(outputs['segmentation']) > 0.5
            intersection = (pred_mask * masks).sum()
            union = pred_mask.sum() + masks.sum()
            dice = (2. * intersection + 1e-5) / (union + 1e-5)
            metrics['seg_dice'] += dice.item()
            
            # Update progress bar
            pbar.set_postfix({
                'cls_acc': f"{100. * metrics['cls_correct'] / metrics['total']:.1f}%",
                'dice': f"{dice.item():.3f}"
            })
    
    num_batches = len(dataloader)
    return {
        'cls_loss': metrics['cls_loss'] / num_batches,
        'seg_loss': metrics['seg_loss'] / num_batches,
        'cls_accuracy': 100. * metrics['cls_correct'] / metrics['total'],
        'seg_dice': metrics['seg_dice'] / num_batches
    }


# ============================================================================
# Main Training Pipeline
# ============================================================================

def main():
    config = {
        # Data paths
        'image_root': 'data/unannotated_processed',
        'mask_root': 'data/segmented',
        'encoder_checkpoint': 'KD_Train/checkpoints_multitask/best_multitask_student.pth',
        
        # Model settings
        'num_classes': 8,
        'freeze_encoder': True,  # Set False for end-to-end fine-tuning
        
        # Training settings
        'batch_size': 8,
        'num_epochs': 5,
        'learning_rate': 1e-4,
        
        # Loss weights
        'alpha_cls': 1.0,      # Classification
        'alpha_seg': 2.0,      # Segmentation (higher weight)
        'alpha_uncert': 0.5,   # Uncertainty
        'alpha_xai': 0.5,      # XAI/Rationale
        
        # Other
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_workers': 2,
        'save_dir': 'full_pipeline_checkpoints',
        'train_ratio': 0.6,
        'val_ratio': 0.2,
        'test_ratio': 0.2
    }
    
    print("=" * 80)
    print("Full Multi-Task Training Pipeline")
    print("Encoder: EfficientNet-B0 (KD-trained) + Decoder: BiFPN+U-Net")
    print("=" * 80)
    print(f"Device: {config['device']}")
    print(f"Encoder checkpoint: {config['encoder_checkpoint']}")
    print(f"Encoder frozen: {config['freeze_encoder']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Epochs: {config['num_epochs']}")
    print("=" * 80)
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # ===== Dataset Setup =====
    print("\nLoading dataset...")
    
    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    mask_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    full_dataset = MultiTaskThroatDataset(
        config['image_root'],
        config['mask_root'],
        transform=None
    )
    
    # Split dataset
    total_size = len(full_dataset)
    train_size = int(config['train_ratio'] * total_size)
    val_size = int(config['val_ratio'] * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply transforms
    train_dataset.dataset.transform = img_transform
    train_dataset.dataset.mask_transform = mask_transform
    
    val_dataset.dataset.transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_dataset.dataset.mask_transform = mask_transform
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    print(f"✓ Dataset loaded: {len(full_dataset)} total samples")
    print(f"  Train: {train_size} | Val: {val_size} | Test: {test_size}")
    
    # ===== Model Setup =====
    print("\nInitializing model...")
    
    model = FullMultiTaskModel(
        num_classes=config['num_classes'],
        encoder_checkpoint=config['encoder_checkpoint'],
        freeze_encoder=config['freeze_encoder']
    ).to(config['device'])
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Model initialized")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # ===== Optimizer Setup =====
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['learning_rate'],
        weight_decay=1e-4
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['num_epochs']
    )
    
    # ===== Training Loop =====
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)
    
    best_metric = 0.0
    best_epoch = 0
    history = {'train': [], 'val': []}
    
    for epoch in range(1, config['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['num_epochs']}")
        print("-" * 80)
        
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, config['device'], epoch, config)
        
        # Validate
        val_metrics = validate_epoch(model, val_loader, config['device'], epoch, phase='Val')
        
        # Update scheduler
        scheduler.step()
        
        # Save history
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        # Print summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Cls Acc: {train_metrics['cls_accuracy']:.2f}%, Seg Dice: {train_metrics['seg_dice']:.3f}")
        print(f"    ├─ Cls Loss: {train_metrics['cls_loss']:.4f}")
        print(f"    ├─ Seg Loss: {train_metrics['seg_loss']:.4f}")
        print(f"    ├─ Uncert Loss: {train_metrics['uncert_loss']:.4f}")
        print(f"    └─ XAI Loss: {train_metrics['xai_loss']:.4f}")
        print(f"  Val   - Cls Acc: {val_metrics['cls_accuracy']:.2f}%, Seg Dice: {val_metrics['seg_dice']:.3f}")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Combined metric (classification accuracy + segmentation dice)
        combined_metric = val_metrics['cls_accuracy'] + (val_metrics['seg_dice'] * 100)
        
        # Save best model
        if combined_metric > best_metric:
            best_metric = combined_metric
            best_epoch = epoch
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'config': config
            }
            
            torch.save(checkpoint, os.path.join(config['save_dir'], 'best_full_model.pth'))
            print(f"  ✓ Saved best model (Combined Metric: {combined_metric:.2f})")
        
        # Save latest checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, os.path.join(config['save_dir'], 'latest_checkpoint.pth'))
    
    # ===== Final Evaluation =====
    print("\n" + "=" * 80)
    print("Final Evaluation on Test Set")
    print("=" * 80)
    
    # Create test loader
    test_dataset.dataset.transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_dataset.dataset.mask_transform = mask_transform
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    # Load best model
    best_checkpoint = torch.load(os.path.join(config['save_dir'], 'best_full_model.pth'))
    model.load_state_dict(best_checkpoint['model_state_dict'])
    
    # Evaluate
    test_metrics = validate_epoch(model, test_loader, config['device'], epoch=0, phase='Test')
    
    print(f"\nTest Results:")
    print(f"  Classification Accuracy: {test_metrics['cls_accuracy']:.2f}%")
    print(f"  Segmentation Dice Score: {test_metrics['seg_dice']:.3f}")
    print(f"  Classification Loss: {test_metrics['cls_loss']:.4f}")
    print(f"  Segmentation Loss: {test_metrics['seg_loss']:.4f}")
    
    # Save training history
    history_path = os.path.join(config['save_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save test results
    test_results = {
        'best_epoch': best_epoch,
        'test_metrics': test_metrics,
        'config': config
    }
    with open(os.path.join(config['save_dir'], 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Val Combined Metric: {best_metric:.2f}")
    print(f"Test Classification Accuracy: {test_metrics['cls_accuracy']:.2f}%")
    print(f"Test Segmentation Dice: {test_metrics['seg_dice']:.3f}")
    print(f"Models saved to: {config['save_dir']}")
    print("=" * 80)


if __name__ == '__main__':
    main()
