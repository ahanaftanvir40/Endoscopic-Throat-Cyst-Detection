# library import korlam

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


# ============================================================================
# Dataset Class for Classification (unannotated_processed)
# ============================================================================

class ThroatCystDataset(Dataset):
    """Dataset for throat cyst classification using unannotated_processed images."""
    
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: Path to unannotated_Processed directory
            transform: Optional transform to be applied on images
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        # 8 classes: cyst, growth, inflammation, lesion, nodules, normal, polyp, swelling
        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        # Collect all image paths and labels
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            for img_path in class_dir.glob('*.png'):
                self.samples.append((str(img_path), self.class_to_idx[class_name]))
        
        print(f"Loaded {len(self.samples)} images from {len(self.classes)} classes")
        print(f"Classes: {self.classes}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


# ============================================================================
# Teacher Models
# ============================================================================

# efficientnetb4 teacher train (CNN teacher)

class EfficientNetB4_Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        model = timm.create_model(
            'efficientnet_b4',
            pretrained=True,
            features_only=True
        )
        self.encoder = model

    def forward(self, x):
        features = self.encoder(x)  # list of feature maps
        return features

# swin-t teacher train (ViT teacher) <-- this is initial model

class SwinT_Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        model = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=True,
            features_only=True
        )
        self.encoder = model

    def forward(self, x):
        features = self.encoder(x)
        return features


# vit teacher train (ViT teacher) <-- this is for jodi swin-t jodi underfit kore

class ViT_Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        model = timm.create_model(
            'vit_small_patch16_224',
            pretrained=True,
            features_only=True
        )
        self.encoder = model

    def forward(self, x):
        features = self.encoder(x)
        return features


# convnext-base teacher train <-- this is for extra accuracy

class ConvNeXtB_Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        model = timm.create_model(
            'convnext_base',
            pretrained=True,
            features_only=True
        )
        self.encoder = model

    def forward(self, x):
        features = self.encoder(x)
        return features

# efficientnetb0 student model train

class EfficientNetB0_Student(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.encoder = timm.create_model(
            'efficientnet_b0',
            pretrained=True,
            features_only=True
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        final_feat = features[-1]
        pooled = self.global_pool(final_feat).flatten(1)
        logits = self.classifier(pooled)
        return logits, features


# ============================================================================
# Feature Projection Module (Channel Alignment)
# ============================================================================

# teacher-student model0er channel size different, eta spatial structure change korena but semantic channels and eta extreamly cheap operations

class FeatureProjector(nn.Module):
    """Projects teacher features to match student feature dimensions."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.proj(x)


class MultiTeacherProjectors(nn.Module):
    """Feature projectors for all teachers to match student dimensions."""
    def __init__(self):
        super().__init__()
        # Student EfficientNetB0 last 3 feature map channels: [40, 112, 320]
        # We'll project all teachers to match these dimensions
        
        # EfficientNetB4 last 3 stages: [160, 272, 448] -> [40, 112, 320]
        self.effb4_projs = nn.ModuleList([
            FeatureProjector(160, 40),
            FeatureProjector(272, 112),
            FeatureProjector(448, 320)
        ])
        
        # Swin-T last 3 stages: [192, 384, 768] -> [40, 112, 320]
        self.swin_projs = nn.ModuleList([
            FeatureProjector(192, 40),
            FeatureProjector(384, 112),
            FeatureProjector(768, 320)
        ])
        
        # ConvNeXt-Base last 3 stages: [256, 512, 1024] -> [40, 112, 320]
        self.convnext_projs = nn.ModuleList([
            FeatureProjector(256, 40),
            FeatureProjector(512, 112),
            FeatureProjector(1024, 320)
        ])
    
    def forward(self, teacher_name, features):
        """
        Args:
            teacher_name: 'effb4', 'swin', or 'convnext'
            features: List of feature maps from teacher (last 3 stages)
        Returns:
            List of projected features matching student dimensions
        """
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
# Knowledge Distillation Loss Functions
# ============================================================================

# student feature maps numerically close kora lagbe, strong constraint,

def feature_loss(student_feats, teacher_feats):
    """MSE loss between student and teacher feature maps."""
    loss = 0
    for fs, ft in zip(student_feats, teacher_feats):
        # Ensure spatial dimensions match
        if fs.shape[2:] != ft.shape[2:]:
            ft = F.interpolate(ft, size=fs.shape[2:], mode='bilinear', align_corners=False)
        loss += F.mse_loss(fs, ft)
    return loss / len(student_feats)


# ============================================================================
# Attention Distillation
# ============================================================================

def attention_map(feat):
    """Generate attention map from feature tensor."""
    # Spatial attention: average absolute activation across channels
    attn = torch.mean(torch.abs(feat), dim=1, keepdim=True)
    # Normalize to get attention distribution
    return F.normalize(attn, p=2, dim=(2, 3))


def attention_loss(student_feats, teacher_feats):
    """L1 loss between attention maps of student and teacher."""
    loss = 0
    for fs, ft in zip(student_feats, teacher_feats):
        # Ensure spatial dimensions match
        if fs.shape[2:] != ft.shape[2:]:
            ft = F.interpolate(ft, size=fs.shape[2:], mode='bilinear', align_corners=False)
        
        attn_s = attention_map(fs)
        attn_t = attention_map(ft)
        loss += F.l1_loss(attn_s, attn_t)
    return loss / len(student_feats)


# ============================================================================
# Training and Validation Functions
# ============================================================================


def train_student(
    student,
    teachers,
    projectors,
    dataloader,
    optimizer,
    device,
    alpha=1.0,
    beta=1.0,
    epoch=0
):
    """
    Train student model with knowledge distillation from multiple teachers.
    
    Args:
        student: Student model
        teachers: Dictionary of teacher models {'effb4': model1, 'swin': model2, 'convnext': model3}
        projectors: MultiTeacherProjectors module
        dataloader: Training data loader
        optimizer: Optimizer for student
        device: Device to train on
        alpha: Weight for feature distillation loss
        beta: Weight for attention distillation loss
        epoch: Current epoch number
    
    Returns:
        Dictionary with average losses
    """
    student.train()
    projectors.train()
    
    # Set all teachers to eval mode
    for teacher in teachers.values():
        teacher.eval()

    total_loss = 0
    total_task_loss = 0
    total_feat_loss = 0
    total_attn_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # ---- Teacher Forward (No Grad) ----
        with torch.no_grad():
            teacher_features = {}
            
            # Get features from all 3 teachers
            for teacher_name, teacher in teachers.items():
                feats = teacher(images)
                # Project teacher features to match student dimensions
                projected_feats = projectors(teacher_name, feats)
                teacher_features[teacher_name] = projected_feats

        # ---- Student Forward ----
        logits, student_feats = student(images)
        student_feats = student_feats[-3:]  # Last 3 feature stages

        # ---- Task Loss (Classification) ----
        task_loss = F.cross_entropy(logits, labels)

        # ---- KD Loss: Aggregate from all 3 teachers ----
        kd_feat_loss = 0
        kd_attn_loss = 0

        # Average knowledge from all teachers
        for teacher_name, tf in teacher_features.items():
            kd_feat_loss += feature_loss(student_feats, tf)
            kd_attn_loss += attention_loss(student_feats, tf)

        # Average over number of teachers
        kd_feat_loss /= len(teachers)
        kd_attn_loss /= len(teachers)

        # ---- Total Loss ----
        loss = task_loss + alpha * kd_feat_loss + beta * kd_attn_loss

        # ---- Backward & Optimize ----
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # ---- Metrics ----
        total_loss += loss.item()
        total_task_loss += task_loss.item()
        total_feat_loss += kd_feat_loss.item()
        total_attn_loss += kd_attn_loss.item()
        
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    # Return average metrics
    num_batches = len(dataloader)
    return {
        'loss': total_loss / num_batches,
        'task_loss': total_task_loss / num_batches,
        'feat_loss': total_feat_loss / num_batches,
        'attn_loss': total_attn_loss / num_batches,
        'accuracy': 100. * correct / total
    }


def validate(student, dataloader, device, epoch=0, phase='Val'):
    """
    Validate student model.
    
    Args:
        student: Student model
        dataloader: Validation data loader
        device: Device to validate on
        epoch: Current epoch number
        phase: 'Val' or 'Test'
    
    Returns:
        Dictionary with validation metrics
    """
    student.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [{phase}]")
    
    with torch.no_grad():
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            logits, _ = student(images)
            loss = F.cross_entropy(logits, labels)
            
            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    return {
        'loss': total_loss / len(dataloader),
        'accuracy': 100. * correct / total
    }


# ============================================================================
# Main Training Pipeline
# ============================================================================

def main():
    # ---- Configuration ----
    # Colab-friendly paths (adjust if your folder structure is different in Colab)
    config = {
        'data_root': '/content/unannotated_Processed',  # Adjust this path based on your Colab setup
        'save_dir': '/content/KD_Train/checkpoints',
        'num_classes': 8,
        'batch_size': 16,  # Reduce to 8 if you get OOM errors in Colab
        'num_epochs': 50,
        'learning_rate': 1e-3,
        'alpha': 1.0,  # Feature distillation weight
        'beta': 1.0,   # Attention distillation weight
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',  # Colab typically has CUDA
        'num_workers': 2,  # Lower for Colab to avoid issues
        'train_ratio': 0.6,
        'val_ratio': 0.2,
        'test_ratio': 0.2
    }
    
    print("=" * 80)
    print("Knowledge Distillation Training Pipeline")
    print("=" * 80)
    print(f"Device: {config['device']}")
    print(f"Data root: {config['data_root']}")
    print(f"Num classes: {config['num_classes']}")
    print(f"Split ratio: {config['train_ratio']}/{config['val_ratio']}/{config['test_ratio']}")
    print("=" * 80)
    
    # ---- Create save directory ----
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # ---- Data Transforms ----
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # ---- Load Dataset ----
    print("\nLoading dataset...")
    full_dataset = ThroatCystDataset(config['data_root'], transform=None)
    
    # ---- Split Dataset: 60% train, 20% val, 20% test (reserved) ----
    total_size = len(full_dataset)
    train_size = int(config['train_ratio'] * total_size)
    val_size = int(config['val_ratio'] * total_size)
    test_size = total_size - train_size - val_size
    
    print(f"\nDataset split:")
    print(f"  Train: {train_size} samples ({config['train_ratio']*100:.0f}%)")
    print(f"  Val: {val_size} samples ({config['val_ratio']*100:.0f}%)")
    print(f"  Test (reserved): {test_size} samples ({config['test_ratio']*100:.0f}%)")
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply transforms
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = test_transform
    test_dataset.dataset.transform = test_transform
    
    # ---- Data Loaders ----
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
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    # Save test dataset indices for later use
    test_indices_path = os.path.join(config['save_dir'], 'test_indices.json')
    with open(test_indices_path, 'w') as f:
        json.dump(test_dataset.indices, f)
    print(f"\nSaved test indices to: {test_indices_path}")
    
    # ---- Initialize Models ----
    device = config['device']
    print(f"\nInitializing models on {device}...")
    
    # Teachers
    teacher_effb4 = EfficientNetB4_Teacher().to(device)
    teacher_swin = SwinT_Teacher().to(device)
    teacher_convnext = ConvNeXtB_Teacher().to(device)
    
    teachers = {
        'effb4': teacher_effb4,
        'swin': teacher_swin,
        'convnext': teacher_convnext
    }
    
    print("  ✓ Loaded 3 teacher models (EfficientNetB4, Swin-T, ConvNeXt-Base)")
    
    # Student
    student = EfficientNetB0_Student(num_classes=config['num_classes']).to(device)
    print("  ✓ Loaded student model (EfficientNetB0)")
    
    # Feature Projectors
    projectors = MultiTeacherProjectors().to(device)
    print("  ✓ Initialized feature projectors for all teachers")
    
    # ---- Optimizer & Scheduler ----
    # Only optimize student and projectors (teachers are frozen)
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(projectors.parameters()),
        lr=config['learning_rate'],
        weight_decay=1e-4
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config['num_epochs']
    )
    
    print("  ✓ Initialized optimizer and scheduler")
    
    # ---- Training Loop ----
    print("\n" + "=" * 80)
    print("Starting Knowledge Distillation Training")
    print("=" * 80)
    
    best_val_acc = 0.0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    for epoch in range(1, config['num_epochs'] + 1):
        print(f"\nEpoch {epoch}/{config['num_epochs']}")
        print("-" * 80)
        
        # Train
        train_metrics = train_student(
            student=student,
            teachers=teachers,
            projectors=projectors,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            alpha=config['alpha'],
            beta=config['beta'],
            epoch=epoch
        )
        
        # Validate
        val_metrics = validate(student, val_loader, device, epoch, 'Val')
        
        # Update scheduler
        scheduler.step()
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%")
        print(f"    ├─ Task Loss: {train_metrics['task_loss']:.4f}")
        print(f"    ├─ Feature Loss: {train_metrics['feat_loss']:.4f}")
        print(f"    └─ Attention Loss: {train_metrics['attn_loss']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            checkpoint_path = os.path.join(config['save_dir'], 'best_student.pth')
            torch.save({
                'epoch': epoch,
                'student_state_dict': student.state_dict(),
                'projectors_state_dict': projectors.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'config': config
            }, checkpoint_path)
            print(f"  ✓ Saved best model (Val Acc: {best_val_acc:.2f}%)")
        
        # Save latest model
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(config['save_dir'], f'student_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'student_state_dict': student.state_dict(),
                'projectors_state_dict': projectors.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_metrics['accuracy'],
                'config': config
            }, checkpoint_path)
            print(f"  ✓ Saved checkpoint at epoch {epoch}")
    
    # ---- Final Evaluation on Test Set ----
    print("\n" + "=" * 80)
    print("Final Evaluation on Reserved Test Set")
    print("=" * 80)
    
    # Load best model
    best_checkpoint = torch.load(os.path.join(config['save_dir'], 'best_student.pth'))
    student.load_state_dict(best_checkpoint['student_state_dict'])
    
    test_metrics = validate(student, test_loader, device, epoch=0, phase='Test')
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    print(f"  Accuracy: {test_metrics['accuracy']:.2f}%")
    
    # Save training history
    history_path = os.path.join(config['save_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved training history to: {history_path}")
    
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Test Accuracy: {test_metrics['accuracy']:.2f}%")
    print(f"Models saved to: {config['save_dir']}")


if __name__ == '__main__':
    main()
