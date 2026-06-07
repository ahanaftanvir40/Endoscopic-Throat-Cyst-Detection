"""
MedNeXt-S + Mamba Baseline Training Script
===========================================

Trains MedNeXtMamba on the same dataset, directory structure, 60/20/20 split,
and seed=42 as the proposed model (KD_Train/multitask_index.py, full_pipeline.py).

Both classification and segmentation heads are trained jointly using the same
loss weights as the proposed full pipeline (alpha_cls=1.0, alpha_seg=2.0).

Usage
-----
    # From project root:
    python evaluation/baselines/train_mednext_mamba.py
    python evaluation/baselines/train_mednext_mamba.py --epochs 30 --batch-size 4
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "KD_Train"))

# ---------------------------------------------------------------------------
# Constants matching the proposed model's training config
# ---------------------------------------------------------------------------
IMAGE_ROOT  = PROJECT_ROOT / "data" / "unannotated_processed"
MASK_ROOT   = PROJECT_ROOT / "data" / "segmented"
SAVE_DIR    = PROJECT_ROOT / "evaluation" / "baselines" / "checkpoints"
NUM_CLASSES = 8
IMAGE_SIZE  = 224
MEAN        = [0.485, 0.456, 0.406]
STD         = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------------------
# Transforms — identical to proposed model
# ---------------------------------------------------------------------------
def train_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def mask_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


# ---------------------------------------------------------------------------
# Dice loss (identical to full_pipeline.py)
# ---------------------------------------------------------------------------
def dice_loss(pred, target, smooth=1e-5):
    """Dice loss for binary segmentation. pred is raw logits."""
    pred   = torch.sigmoid(pred)
    p_flat = pred.view(-1)
    t_flat = target.view(-1)
    intersection = (p_flat * t_flat).sum()
    return 1 - (2. * intersection + smooth) / (p_flat.sum() + t_flat.sum() + smooth)


# ---------------------------------------------------------------------------
# Data loading — identical split to encoder training
# ---------------------------------------------------------------------------
def build_dataloaders(batch_size: int, num_workers: int):
    from multitask_index import MultiTaskThroatDataset

    print("\nLoading dataset...")
    full_dataset = MultiTaskThroatDataset(
        str(IMAGE_ROOT),
        str(MASK_ROOT),
        transform=None,
        mask_transform=None,
    )

    total      = len(full_dataset)
    train_size = int(0.6 * total)
    val_size   = int(0.2 * total)
    test_size  = total - train_size - val_size

    train_ds, val_ds, test_ds = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_ds.dataset.transform      = train_transform()
    train_ds.dataset.mask_transform = mask_transform()
    val_ds.dataset.transform        = eval_transform()
    val_ds.dataset.mask_transform   = mask_transform()
    test_ds.dataset.transform       = eval_transform()
    test_ds.dataset.mask_transform  = mask_transform()

    print(f"  Total: {total} | Train: {train_size} | Val: {val_size} | Test: {test_size}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Train / validate helpers
# ---------------------------------------------------------------------------
def train_epoch(model, loader, optimizer, device, epoch, alpha_cls, alpha_seg):
    model.train()
    total_loss = cls_correct = total = seg_dice_sum = 0
    n_batches  = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for batch in pbar:
        images, masks, labels = batch
        images = images.to(device)
        masks  = masks.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        out = model(images)

        # Resize segmentation output to match mask size if needed
        seg_out = out["segmentation"]
        if seg_out.shape[-2:] != masks.shape[-2:]:
            seg_out = F.interpolate(seg_out, size=masks.shape[-2:],
                                    mode="bilinear", align_corners=False)

        cls_loss = F.cross_entropy(out["classification"], labels)
        seg_loss = F.binary_cross_entropy_with_logits(seg_out, masks) + dice_loss(seg_out, masks)
        loss     = alpha_cls * cls_loss + alpha_seg * seg_loss
        loss.backward()
        optimizer.step()

        # Metrics
        total_loss  += loss.item()
        preds        = out["classification"].argmax(dim=1)
        cls_correct += preds.eq(labels).sum().item()
        total       += labels.size(0)
        n_batches   += 1

        with torch.no_grad():
            pred_mask    = (torch.sigmoid(seg_out) > 0.5).float()
            intersection = (pred_mask * masks).sum()
            union        = pred_mask.sum() + masks.sum()
            dice         = (2. * intersection + 1e-5) / (union + 1e-5)
            seg_dice_sum += dice.item()

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            cls_acc=f"{100.*cls_correct/total:.1f}%",
            dice=f"{dice.item():.3f}",
        )

    return {
        "loss":     total_loss / n_batches,
        "accuracy": 100. * cls_correct / total,
        "dice":     seg_dice_sum / n_batches,
    }


@torch.no_grad()
def eval_epoch(model, loader, device, phase="Val"):
    model.eval()
    cls_correct = total = seg_dice_sum = 0
    n_batches   = 0

    pbar = tqdm(loader, desc=f"[{phase}]")
    for batch in pbar:
        images, masks, labels = batch
        images = images.to(device)
        masks  = masks.to(device)
        labels = labels.to(device)

        out     = model(images)
        seg_out = out["segmentation"]
        if seg_out.shape[-2:] != masks.shape[-2:]:
            seg_out = F.interpolate(seg_out, size=masks.shape[-2:],
                                    mode="bilinear", align_corners=False)

        preds        = out["classification"].argmax(dim=1)
        cls_correct += preds.eq(labels).sum().item()
        total       += labels.size(0)
        n_batches   += 1

        pred_mask    = (torch.sigmoid(seg_out) > 0.5).float()
        intersection = (pred_mask * masks).sum()
        union        = pred_mask.sum() + masks.sum()
        dice         = (2. * intersection + 1e-5) / (union + 1e-5)
        seg_dice_sum += dice.item()

        pbar.set_postfix(
            cls_acc=f"{100.*cls_correct/total:.1f}%",
            dice=f"{dice.item():.3f}",
        )

    return {
        "accuracy": 100. * cls_correct / total,
        "dice":     seg_dice_sum / n_batches,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train MedNeXt-S + Mamba baseline")
    p.add_argument("--epochs",      type=int,   default=20)
    p.add_argument("--batch-size",  type=int,   default=4)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--alpha-cls",   type=float, default=1.0,
                   help="Classification loss weight")
    p.add_argument("--alpha-seg",   type=float, default=2.0,
                   help="Segmentation loss weight (matches full pipeline)")
    p.add_argument("--num-workers", type=int,   default=2)
    p.add_argument("--device",      type=str,   default=None)
    return p.parse_args()


def main():
    args = parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    config = {
        "model":        "MedNeXt-S + Mamba",
        "epochs":       args.epochs,
        "batch_size":   args.batch_size,
        "lr":           args.lr,
        "weight_decay": args.weight_decay,
        "alpha_cls":    args.alpha_cls,
        "alpha_seg":    args.alpha_seg,
        "num_classes":  NUM_CLASSES,
        "image_size":   IMAGE_SIZE,
        "image_root":   str(IMAGE_ROOT),
        "mask_root":    str(MASK_ROOT),
        "split_seed":   42,
        "train_ratio":  0.6,
        "val_ratio":    0.2,
        "test_ratio":   0.2,
        "device":       str(device),
    }

    print("=" * 70)
    print("MedNeXt-S + Mamba Baseline Training")
    print("=" * 70)
    for k, v in config.items():
        print(f"  {k}: {v}")
    print("=" * 70)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = build_dataloaders(
        args.batch_size, args.num_workers
    )

    from mednext_mamba import create_mednext_mamba_baseline
    model = create_mednext_mamba_baseline(num_classes=NUM_CLASSES).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_combined = 0.0
    history       = {"train": [], "val": []}
    start         = time.time()

    for epoch in range(1, args.epochs + 1):
        train_m = train_epoch(model, train_loader, optimizer, device, epoch,
                              args.alpha_cls, args.alpha_seg)
        val_m   = eval_epoch(model, val_loader, device, phase="Val")
        scheduler.step()

        history["train"].append(train_m)
        history["val"].append(val_m)

        # Combined metric: cls_accuracy + dice*100 (same as full_pipeline.py)
        combined = val_m["accuracy"] + val_m["dice"] * 100

        print(f"Epoch {epoch}/{args.epochs} | "
              f"Train Acc: {train_m['accuracy']:.2f}%  Dice: {train_m['dice']:.3f} | "
              f"Val Acc: {val_m['accuracy']:.2f}%  Dice: {val_m['dice']:.3f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        if combined > best_combined:
            best_combined = combined
            torch.save({
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics":          val_m,
                "config":               config,
            }, SAVE_DIR / "best_mednext_mamba.pth")
            print(f"  -> Saved best checkpoint (combined={best_combined:.2f})")

    print("\n" + "=" * 70)
    print("Final Test Evaluation")
    print("=" * 70)
    best_ckpt = torch.load(SAVE_DIR / "best_mednext_mamba.pth", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_m = eval_epoch(model, test_loader, device, phase="Test")
    print(f"Test Accuracy: {test_m['accuracy']:.2f}%  |  Dice: {test_m['dice']:.3f}")

    history["test"]   = test_m
    history["config"] = config
    with open(SAVE_DIR / "mednext_mamba_history.json", "w") as f:
        json.dump(history, f, indent=2)

    elapsed = time.time() - start
    print(f"\nTraining complete in {elapsed/60:.1f} minutes")
    print(f"Checkpoint: {SAVE_DIR / 'best_mednext_mamba.pth'}")


if __name__ == "__main__":
    main()
