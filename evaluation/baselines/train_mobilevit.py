"""
MobileViT-XXS Baseline Training Script
=======================================

Trains MobileViTXXS on the same dataset, directory structure, 60/20/20 split,
and seed=42 as the proposed model's encoder (KD_Train/multitask_index.py).

Classification only (no segmentation head for this variant).

Usage
-----
    # From project root:
    python evaluation/baselines/train_mobilevit.py
    python evaluation/baselines/train_mobilevit.py --epochs 30 --batch-size 8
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
# Path setup — allow running from project root or from evaluation/baselines/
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

    # Reproduce the exact same split used in all other training scripts
    train_ds, val_ds, test_ds = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Apply transforms (must be set on the underlying dataset object)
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
def train_epoch(model, loader, optimizer, device, epoch):
    model.train()
    total_loss = correct = total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for batch in pbar:
        images, masks, labels = batch          # MultiTaskThroatDataset returns (img, mask, label)
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        out    = model(images)
        logits = out.get("classification", out.get("logits"))
        loss   = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds       = logits.argmax(dim=1)
        correct    += preds.eq(labels).sum().item()
        total      += labels.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         acc=f"{100.*correct/total:.1f}%")

    n = len(loader)
    return {"loss": total_loss / n, "accuracy": 100. * correct / total}


@torch.no_grad()
def eval_epoch(model, loader, device, phase="Val"):
    model.eval()
    total_loss = correct = total = 0

    pbar = tqdm(loader, desc=f"[{phase}]")
    for batch in pbar:
        images, masks, labels = batch
        images, labels = images.to(device), labels.to(device)

        out    = model(images)
        logits = out.get("classification", out.get("logits"))
        loss   = F.cross_entropy(logits, labels)

        total_loss += loss.item()
        preds       = logits.argmax(dim=1)
        correct    += preds.eq(labels).sum().item()
        total      += labels.size(0)

        pbar.set_postfix(acc=f"{100.*correct/total:.1f}%")

    n = len(loader)
    return {"loss": total_loss / n, "accuracy": 100. * correct / total}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train MobileViT-XXS baseline")
    p.add_argument("--epochs",      type=int,   default=20)
    p.add_argument("--batch-size",  type=int,   default=8)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--num-workers", type=int,   default=2)
    p.add_argument("--device",      type=str,   default=None)
    return p.parse_args()


def main():
    args = parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    config = {
        "model":        "MobileViT-XXS",
        "epochs":       args.epochs,
        "batch_size":   args.batch_size,
        "lr":           args.lr,
        "weight_decay": args.weight_decay,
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
    print("MobileViT-XXS Baseline Training")
    print("=" * 70)
    for k, v in config.items():
        print(f"  {k}: {v}")
    print("=" * 70)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Data
    train_loader, val_loader, test_loader = build_dataloaders(
        args.batch_size, args.num_workers
    )

    # Model
    from mobilevit_xxs import MobileViTXXS
    model = MobileViTXXS(num_classes=NUM_CLASSES, pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {total_params:,}")

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_val_acc = 0.0
    history      = {"train": [], "val": []}
    start        = time.time()

    for epoch in range(1, args.epochs + 1):
        train_m = train_epoch(model, train_loader, optimizer, device, epoch)
        val_m   = eval_epoch(model, val_loader, device, phase="Val")
        scheduler.step()

        history["train"].append(train_m)
        history["val"].append(val_m)

        print(f"Epoch {epoch}/{args.epochs} | "
              f"Train Loss: {train_m['loss']:.4f}  Acc: {train_m['accuracy']:.2f}% | "
              f"Val Loss: {val_m['loss']:.4f}  Acc: {val_m['accuracy']:.2f}% | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            torch.save({
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics":          val_m,
                "config":               config,
            }, SAVE_DIR / "best_mobilevit.pth")
            print(f"  -> Saved best checkpoint (val_acc={best_val_acc:.2f}%)")

    # Final test evaluation
    print("\n" + "=" * 70)
    print("Final Test Evaluation")
    print("=" * 70)
    best_ckpt = torch.load(SAVE_DIR / "best_mobilevit.pth", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_m = eval_epoch(model, test_loader, device, phase="Test")
    print(f"Test Accuracy: {test_m['accuracy']:.2f}%  |  Loss: {test_m['loss']:.4f}")

    # Save training history
    history["test"] = test_m
    history["config"] = config
    with open(SAVE_DIR / "mobilevit_history.json", "w") as f:
        json.dump(history, f, indent=2)

    elapsed = time.time() - start
    print(f"\nTraining complete in {elapsed/60:.1f} minutes")
    print(f"Best val accuracy: {best_val_acc:.2f}%")
    print(f"Checkpoint: {SAVE_DIR / 'best_mobilevit.pth'}")


if __name__ == "__main__":
    main()
