# library import korlam

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm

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


# teacher-student model0er channel size different, eta spatial structure change korena but semantic channels and eta extreamly cheap operations

class FeatureProjector(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.proj(x)


proj_effb4 = FeatureProjector(448, 112)   # example
proj_swin  = FeatureProjector(384, 112)
proj_conv  = FeatureProjector(512, 112)


# student feature maps numerically close kora lagbe, strong constraint,

def feature_loss(student_feats, teacher_feats):
    loss = 0
    for fs, ft in zip(student_feats, teacher_feats):
        loss += F.mse_loss(fs, ft)
    return loss

# attention distillation

def attention_map(feat):
    return F.normalize(
        torch.mean(torch.abs(feat), dim=1, keepdim=True),
        p=2,
        dim=(2, 3)
    )

def attention_loss(student_feats, teacher_feats):
    loss = 0
    for fs, ft in zip(student_feats, teacher_feats):
        loss += F.l1_loss(attention_map(fs), attention_map(ft))
    return loss


def train_student(
    student,
    teachers,
    projectors,
    dataloader,
    optimizer,
    device,
    alpha=1.0,
    beta=1.0
):
    student.train()
    for t in teachers:
        t.eval()

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # ---- Teacher Forward (No Grad) ----
        with torch.no_grad():
            teacher_features = []
            for teacher, proj in zip(teachers, projectors):
                feats = teacher(images)
                teacher_features.append(
                    [proj(f) for f in feats[-3:]]
                )

        # ---- Student Forward ----
        logits, student_feats = student(images)
        student_feats = student_feats[-3:]

        # ---- Task Loss ----
        task_loss = F.cross_entropy(logits, labels)

        # ---- KD Loss ----
        kd_feat_loss = 0
        kd_attn_loss = 0

        for tf in teacher_features:
            kd_feat_loss += feature_loss(student_feats, tf)
            kd_attn_loss += attention_loss(student_feats, tf)

        kd_feat_loss /= len(teachers)
        kd_attn_loss /= len(teachers)

        total_loss = task_loss + alpha * kd_feat_loss + beta * kd_attn_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()


student.eval()
logits, _ = student(image)
