# Multi-Task Knowledge Distillation: Classification + Segmentation
# 3 Teachers + 1 Student learning both tasks simultaneously

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader, random_split
import timm
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
import cv2


# ============================================================================
# Multi-Task Dataset (Classification + Segmentation)
# ============================================================================

class MultiTaskThroatDataset(Dataset):
    """
    Multi-task dataset for throat cyst detection.
    - Images: from unannotated_Processed (8 classes)
    - Masks: from annotated_Processed (7 classes, no normal)
    - Classification: 8 classes
    - Segmentation: Binary mask (has disease or not)
    """
    
    def __init__(self, unannotated_root, annotated_root, transform=None, mask_transform=None):
        """
        Args:
            unannotated_root: Path to unannotated_Processed (images for all 8 classes)
            annotated_root: Path to annotated_Processed (masks for 7 classes, no normal)
            transform: Transform for images
            mask_transform: Transform for masks
        """
        self.unannotated_root = Path(unannotated_root)
        self.annotated_root = Path(annotated_root)
        self.transform = transform
        self.mask_transform = mask_transform
        
        # 8 classes for classification
        self.classes = sorted([d.name for d in self.unannotated_root.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        # Collect samples
        self.samples = []
        for class_name in self.classes:
            class_dir = self.unannotated_root / class_name
            
            for img_path in class_dir.glob('*.png'):
                img_name = img_path.name
                
                # For normal class, no mask exists
                if class_name == 'normal':
                    mask_path = None
                else:
                    # Look for corresponding mask in annotated_Processed
                    mask_path = self.annotated_root / class_name / img_name
                    if not mask_path.exists():
                        # Try alternative naming conventions
                        mask_path = self.annotated_root / class_name / img_name.replace('.png', '_mask.png')
                        if not mask_path.exists():
                            mask_path = None
                
                self.samples.append({
                    'image_path': str(img_path),
                    'mask_path': str(mask_path) if mask_path else None,
                    'class_idx': self.class_to_idx[class_name],
                    'class_name': class_name
                })
        
        print(f"Loaded {len(self.samples)} samples from {len(self.classes)} classes")
        print(f"Classes: {self.classes}")
        
        # Count samples with masks
        with_masks = sum(1 for s in self.samples if s['mask_path'] is not None)
        print(f"Samples with masks: {with_masks}/{len(self.samples)}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        
        # Load or create mask
        if sample['mask_path'] and os.path.exists(sample['mask_path']):
            # Load actual mask
            mask = Image.open(sample['mask_path']).convert('L')
        else:
            # Create empty mask for normal class
            mask = Image.new('L', image.size, 0)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        if self.mask_transform:
            mask = self.mask_transform(mask)
        else:
            # Default mask transform
            mask = transforms.Resize((224, 224))(mask)
            mask = transforms.ToTensor()(mask)
            # Binarize mask
            mask = (mask > 0.5).float()
        
        return image, mask, sample['class_idx']


# ============================================================================
# Multi-Task Teacher Models (Classification + Segmentation)
# ============================================================================

class MultiTaskTeacher(nn.Module):
    """Base class for multi-task teachers."""
    def __init__(self, encoder, encoder_channels, num_classes=8):
        super().__init__()
        self.encoder = encoder
        
        # Classification head
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(encoder_channels[-1], num_classes)
        
        # Segmentation head (simple decoder)
        self.seg_head = nn.Sequential(
            nn.Conv2d(encoder_channels[-1], 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1)  # Binary segmentation
        )
    
    def forward(self, x):
        # Extract features
        features = self.encoder(x)
        
        # Classification
        pooled = self.cls_pool(features[-1]).flatten(1)
        cls_logits = self.classifier(pooled)
        
        # Segmentation
        seg_logits = self.seg_head(features[-1])
        seg_logits = F.interpolate(seg_logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        return cls_logits, seg_logits, features


class EfficientNetB4_MultiTask(MultiTaskTeacher):
    def __init__(self, num_classes=8):
        encoder = timm.create_model('efficientnet_b4', pretrained=True, features_only=True)
        # EfficientNetB4 channels: [24, 32, 56, 160, 448]
        super().__init__(encoder, [24, 32, 56, 160, 448], num_classes)


class SwinT_MultiTask(MultiTaskTeacher):
    def __init__(self, num_classes=8):
        encoder = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, features_only=True)
        # Swin-T channels: [96, 192, 384, 768]
        super().__init__(encoder, [96, 192, 384, 768], num_classes)


class ConvNeXtB_MultiTask(MultiTaskTeacher):
    def __init__(self, num_classes=8):
        encoder = timm.create_model('convnext_base', pretrained=True, features_only=True)
        # ConvNeXt-Base channels: [128, 256, 512, 1024]
        super().__init__(encoder, [128, 256, 512, 1024], num_classes)


# ============================================================================
# Multi-Task Student Model
# ============================================================================

class EfficientNetB0_MultiTaskStudent(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.encoder = timm.create_model('efficientnet_b0', pretrained=True, features_only=True)
        # EfficientNetB0 channels: [16, 24, 40, 112, 320]
        
        # Classification head
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(320, num_classes)
        
        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(320, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1)
        )
    
    def forward(self, x):
        # Extract features
        features = self.encoder(x)
        
        # Classification
        pooled = self.cls_pool(features[-1]).flatten(1)
        cls_logits = self.classifier(pooled)
        
        # Segmentation
        seg_logits = self.seg_head(features[-1])
        seg_logits = F.interpolate(seg_logits, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        return cls_logits, seg_logits, features


# ============================================================================
# Feature Projectors for Knowledge Distillation
# ============================================================================

class MultiTaskProjectors(nn.Module):
    """Projects teacher features to match student dimensions."""
    def __init__(self):
        super().__init__()
        # Student EfficientNetB0 last 3 feature channels: [40, 112, 320]
        
        # EfficientNetB4: [56, 160, 448] -> [40, 112, 320]
        self.effb4_projs = nn.ModuleList([
            nn.Conv2d(56, 40, 1),
            nn.Conv2d(160, 112, 1),
            nn.Conv2d(448, 320, 1)
        ])
        
        # Swin-T: [192, 384, 768] -> [40, 112, 320]
        self.swin_projs = nn.ModuleList([
            nn.Conv2d(192, 40, 1),
            nn.Conv2d(384, 112, 1),
            nn.Conv2d(768, 320, 1)
        ])
        
        # ConvNeXt: [256, 512, 1024] -> [40, 112, 320]
        self.convnext_projs = nn.ModuleList([
            nn.Conv2d(256, 40, 1),
            nn.Conv2d(512, 112, 1),
            nn.Conv2d(1024, 320, 1)
        ])
    
    def forward(self, teacher_name, features):
        if teacher_name == 'effb4':
            projs = self.effb4_projs
        elif teacher_name == 'swin':
            projs = self.swin_projs
        elif teacher_name == 'convnext':
            projs = self.convnext_projs
        else:
            raise ValueError(f"Unknown teacher: {teacher_name}")
        
        projected = []
        for feat, proj in zip(features[-3:], projs):
            projected.append(proj(feat))
        return projected


# ============================================================================
# Loss Functions
# ============================================================================

def dice_loss(pred, target, smooth=1e-5):
    """Dice loss for segmentation."""
    pred = torch.sigmoid(pred)
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice


def feature_distillation_loss(student_feats, teacher_feats):
    """MSE loss between student and teacher features."""
    loss = 0
    for fs, ft in zip(student_feats, teacher_feats):
        if fs.shape[2:] != ft.shape[2:]:
            ft = F.interpolate(ft, size=fs.shape[2:], mode='bilinear', align_corners=False)
        loss += F.mse_loss(fs, ft)
    return loss / len(student_feats)


def attention_map(feat):
    """Generate spatial attention map."""
    attn = torch.mean(torch.abs(feat), dim=1, keepdim=True)
    return F.normalize(attn, p=2, dim=(2, 3))


def attention_distillation_loss(student_feats, teacher_feats):
    """Attention transfer loss."""
    loss = 0
    for fs, ft in zip(student_feats, teacher_feats):
        if fs.shape[2:] != ft.shape[2:]:
            ft = F.interpolate(ft, size=fs.shape[2:], mode='bilinear', align_corners=False)
        loss += F.l1_loss(attention_map(fs), attention_map(ft))
    return loss / len(student_feats)


# ============================================================================
# Training Function
# ============================================================================

def train_multitask(
    student,
    teachers,
    projectors,
    dataloader,
    optimizer,
    device,
    alpha_feat=1.0,
    alpha_attn=1.0,
    beta_cls=1.0,
    beta_seg=1.0,
    epoch=0
):
    """
    Train student with multi-task learning + knowledge distillation.
    
    Loss = Classification Loss + Segmentation Loss 
           + Feature KD + Attention KD (for both tasks)
    """
    student.train()
    projectors.train()
    
    for teacher in teachers.values():
        teacher.eval()
    
    metrics = {
        'total_loss': 0, 'cls_loss': 0, 'seg_loss': 0,
        'feat_kd': 0, 'attn_kd': 0,
        'cls_correct': 0, 'total': 0, 'seg_dice': 0
    }
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for images, masks, labels in pbar:
        images = images.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        
        # ---- Teacher Forward (No Grad) ----
        with torch.no_grad():
            teacher_outputs = {}
            for name, teacher in teachers.items():
                cls_logits, seg_logits, feats = teacher(images)
                projected_feats = projectors(name, feats)
                teacher_outputs[name] = {
                    'cls_logits': cls_logits,
                    'seg_logits': seg_logits,
                    'features': projected_feats
                }
        
        # ---- Student Forward ----
        student_cls, student_seg, student_feats = student(images)
        student_feats = student_feats[-3:]
        
        # ---- Task Losses ----
        # Classification loss
        cls_loss = F.cross_entropy(student_cls, labels)
        
        # Segmentation loss (Dice + BCE)
        seg_bce = F.binary_cross_entropy_with_logits(student_seg, masks)
        seg_dice = dice_loss(student_seg, masks)
        seg_loss = seg_bce + seg_dice
        
        # ---- Knowledge Distillation Losses ----
        feat_kd_loss = 0
        attn_kd_loss = 0
        cls_kd_loss = 0
        seg_kd_loss = 0
        
        for name, outputs in teacher_outputs.items():
            # Feature & Attention KD
            feat_kd_loss += feature_distillation_loss(student_feats, outputs['features'])
            attn_kd_loss += attention_distillation_loss(student_feats, outputs['features'])
            
            # Logit distillation for classification (soft targets)
            cls_kd_loss += F.kl_div(
                F.log_softmax(student_cls / 3.0, dim=1),
                F.softmax(outputs['cls_logits'] / 3.0, dim=1),
                reduction='batchmean'
            ) * (3.0 ** 2)
            
            # Segmentation KD
            seg_kd_loss += F.mse_loss(
                torch.sigmoid(student_seg),
                torch.sigmoid(outputs['seg_logits'])
            )
        
        # Average over teachers
        num_teachers = len(teachers)
        feat_kd_loss /= num_teachers
        attn_kd_loss /= num_teachers
        cls_kd_loss /= num_teachers
        seg_kd_loss /= num_teachers
        
        # ---- Total Loss ----
        total_loss = (
            beta_cls * cls_loss +
            beta_seg * seg_loss +
            alpha_feat * feat_kd_loss +
            alpha_attn * attn_kd_loss +
            0.5 * cls_kd_loss +
            0.5 * seg_kd_loss
        )
        
        # ---- Backward ----
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # ---- Metrics ----
        metrics['total_loss'] += total_loss.item()
        metrics['cls_loss'] += cls_loss.item()
        metrics['seg_loss'] += seg_loss.item()
        metrics['feat_kd'] += feat_kd_loss.item()
        metrics['attn_kd'] += attn_kd_loss.item()
        
        _, predicted = student_cls.max(1)
        metrics['total'] += labels.size(0)
        metrics['cls_correct'] += predicted.eq(labels).sum().item()
        
        # Dice score for segmentation
        pred_mask = (torch.sigmoid(student_seg) > 0.5).float()
        intersection = (pred_mask * masks).sum()
        union = pred_mask.sum() + masks.sum()
        dice_score = (2. * intersection + 1e-5) / (union + 1e-5)
        metrics['seg_dice'] += dice_score.item()
        
        # Update progress
        pbar.set_postfix({
            'loss': f'{total_loss.item():.4f}',
            'cls_acc': f'{100.*metrics["cls_correct"]/metrics["total"]:.1f}%',
            'dice': f'{dice_score.item():.3f}'
        })
    
    # Average metrics
    num_batches = len(dataloader)
    return {
        'loss': metrics['total_loss'] / num_batches,
        'cls_loss': metrics['cls_loss'] / num_batches,
        'seg_loss': metrics['seg_loss'] / num_batches,
        'feat_kd': metrics['feat_kd'] / num_batches,
        'attn_kd': metrics['attn_kd'] / num_batches,
        'cls_accuracy': 100. * metrics['cls_correct'] / metrics['total'],
        'seg_dice': metrics['seg_dice'] / num_batches
    }


def validate_multitask(student, dataloader, device, epoch=0, phase='Val'):
    """Validate multi-task student."""
    student.eval()
    
    metrics = {
        'cls_loss': 0, 'seg_loss': 0,
        'cls_correct': 0, 'total': 0, 'seg_dice': 0
    }
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [{phase}]")
    
    with torch.no_grad():
        for images, masks, labels in pbar:
            images = images.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            
            cls_logits, seg_logits, _ = student(images)
            
            # Classification
            cls_loss = F.cross_entropy(cls_logits, labels)
            _, predicted = cls_logits.max(1)
            metrics['cls_correct'] += predicted.eq(labels).sum().item()
            metrics['total'] += labels.size(0)
            metrics['cls_loss'] += cls_loss.item()
            
            # Segmentation
            seg_bce = F.binary_cross_entropy_with_logits(seg_logits, masks)
            seg_dice = dice_loss(seg_logits, masks)
            seg_loss = seg_bce + seg_dice
            metrics['seg_loss'] += seg_loss.item()
            
            pred_mask = (torch.sigmoid(seg_logits) > 0.5).float()
            intersection = (pred_mask * masks).sum()
            union = pred_mask.sum() + masks.sum()
            dice_score = (2. * intersection + 1e-5) / (union + 1e-5)
            metrics['seg_dice'] += dice_score.item()
            
            pbar.set_postfix({
                'cls_acc': f'{100.*metrics["cls_correct"]/metrics["total"]:.1f}%',
                'dice': f'{dice_score.item():.3f}'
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
        'unannotated_root': '/content/unannotated_Processed',
        'annotated_root': '/content/annotated_Processed',
        'save_dir': '/content/KD_Train/checkpoints_multitask',
        'num_classes': 8,
        'batch_size': 8,  # Lower for multi-task
        'num_epochs': 50,
        'learning_rate': 1e-3,
        'alpha_feat': 1.0,
        'alpha_attn': 1.0,
        'beta_cls': 1.0,
        'beta_seg': 1.0,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_workers': 2,
        'train_ratio': 0.6,
        'val_ratio': 0.2,
        'test_ratio': 0.2
    }
    
    print("=" * 80)
    print("Multi-Task Knowledge Distillation: Classification + Segmentation")
    print("=" * 80)
    print(f"Device: {config['device']}")
    print(f"Unannotated root: {config['unannotated_root']}")
    print(f"Annotated root: {config['annotated_root']}")
    print("=" * 80)
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # Transforms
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
    
    # Dataset
    print("\nLoading multi-task dataset...")
    full_dataset = MultiTaskThroatDataset(
        config['unannotated_root'],
        config['annotated_root'],
        transform=None
    )
    
    # Split
    total_size = len(full_dataset)
    train_size = int(config['train_ratio'] * total_size)
    val_size = int(config['val_ratio'] * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_dataset.dataset.transform = img_transform
    train_dataset.dataset.mask_transform = mask_transform
    val_dataset.dataset.transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_dataset.dataset.mask_transform = mask_transform
    
    # Loaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                             shuffle=True, num_workers=config['num_workers'], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                           shuffle=False, num_workers=config['num_workers'], pin_memory=True)
    
    # Models
    device = config['device']
    print(f"\nInitializing multi-task models on {device}...")
    
    teachers = {
        'effb4': EfficientNetB4_MultiTask(config['num_classes']).to(device),
        'swin': SwinT_MultiTask(config['num_classes']).to(device),
        'convnext': ConvNeXtB_MultiTask(config['num_classes']).to(device)
    }
    print("  ✓ Loaded 3 multi-task teachers")
    
    student = EfficientNetB0_MultiTaskStudent(config['num_classes']).to(device)
    print("  ✓ Loaded multi-task student")
    
    projectors = MultiTaskProjectors().to(device)
    print("  ✓ Initialized projectors")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(projectors.parameters()),
        lr=config['learning_rate'],
        weight_decay=1e-4
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['num_epochs'])
    
    # Training
    print("\n" + "=" * 80)
    print("Starting Multi-Task Training")
    print("=" * 80)
    
    best_metric = 0.0
    history = {'train': [], 'val': []}
    
    for epoch in range(1, config['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['num_epochs']}")
        print("-" * 80)
        
        train_metrics = train_multitask(
            student, teachers, projectors, train_loader, optimizer, device,
            config['alpha_feat'], config['alpha_attn'],
            config['beta_cls'], config['beta_seg'], epoch
        )
        
        val_metrics = validate_multitask(student, val_loader, device, epoch, 'Val')
        
        scheduler.step()
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train - Cls Acc: {train_metrics['cls_accuracy']:.2f}%, Seg Dice: {train_metrics['seg_dice']:.3f}")
        print(f"  Val   - Cls Acc: {val_metrics['cls_accuracy']:.2f}%, Seg Dice: {val_metrics['seg_dice']:.3f}")
        
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        # Save best (based on combined metric)
        combined_metric = val_metrics['cls_accuracy'] + 100 * val_metrics['seg_dice']
        if combined_metric > best_metric:
            best_metric = combined_metric
            torch.save({
                'epoch': epoch,
                'student_state_dict': student.state_dict(),
                'projectors_state_dict': projectors.state_dict(),
                'config': config
            }, os.path.join(config['save_dir'], 'best_multitask_student.pth'))
            print(f"  ✓ Saved best model (Combined: {combined_metric:.2f})")
    
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
