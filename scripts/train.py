import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.mini_unet import MiniUNet
from src.dataset import CHAOSDataset
from src.losses import DiceBCELoss


parser = argparse.ArgumentParser()

parser.add_argument(
    "--modality",
    choices=["CT", "MR", "combined"],
    default="combined"
)

parser.add_argument("--epochs", type=int, default=5)

args = parser.parse_args()

with open("configs/baseline.yaml") as f:
    cfg = yaml.safe_load(f)

seed = cfg["project"]["seed"]

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

torch.set_num_threads(2)

device = torch.device("cpu")

BATCH_SIZE = cfg["training"]["batch_size"]
LR = cfg["training"]["learning_rate"]

train_data = CHAOSDataset(
    "train", args.modality,
    max_slices=40
)

val_data = CHAOSDataset(
    "val", args.modality
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

model = MiniUNet().to(device)

criterion = DiceBCELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

def run_epoch(loader, training=False):

    model.train(training)

    total_loss = 0.0
    tp = fp = fn = 0
    samples = 0

    with torch.set_grad_enabled(training):

        for images, masks in tqdm(
            loader,
            desc="Train" if training else "Val",
            leave=False
        ):

            images = images.to(device)
            masks = masks.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, masks)

            if training:
                loss.backward()
                optimizer.step()

            with torch.no_grad():

                pred = torch.sigmoid(logits) >= 0.5
                target = masks >= 0.5

                tp += (pred & target).sum().item()
                fp += (pred & ~target).sum().item()
                fn += (~pred & target).sum().item()

            total_loss += loss.item() * len(images)
            samples += len(images)

    eps = 1e-8

    return {
        "loss": total_loss / samples,
        "dice": (2 * tp) / (2 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps)
    }


history = []
best_dice = -1.0

Path("checkpoints").mkdir(exist_ok=True)
Path("results/training").mkdir(
    parents=True, exist_ok=True
)

checkpoint = Path(
    f"checkpoints/{args.modality}_best.pt"
)

start = time.time()

print("\n===== TRAINING CONFIGURATION =====")
print("Model: Mini U-Net")
print("Modality:", args.modality)
print("Device:", device)
print("Epochs:", args.epochs)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LR)
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Parameters:", sum(
    p.numel() for p in model.parameters()
))

for epoch in range(1, args.epochs + 1):

    epoch_start = time.time()

    train_metrics = run_epoch(
        train_loader, training=True
    )

    val_metrics = run_epoch(
        val_loader, training=False
    )

    scheduler.step(val_metrics["dice"])

    elapsed = time.time() - epoch_start

    row = {
        "epoch": epoch,
        "seconds": elapsed,
        "learning_rate": optimizer.param_groups[0]["lr"]
    }

    row.update({
        f"train_{k}": v
        for k, v in train_metrics.items()
    })

    row.update({
        f"val_{k}": v
        for k, v in val_metrics.items()
    })

    history.append(row)

    pd.DataFrame(history).to_csv(
        f"results/training/{args.modality}_history.csv",
        index=False
    )

    print(
        f"Epoch {epoch:02d}/{args.epochs} | "
        f"Train Loss: {train_metrics['loss']:.4f} | "
        f"Train Dice: {train_metrics['dice']:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Dice: {val_metrics['dice']:.4f} | "
        f"Val IoU: {val_metrics['iou']:.4f} | "
        f"Time: {elapsed:.1f}s",
        flush=True
    )

    if val_metrics["dice"] > best_dice:

        best_dice = val_metrics["dice"]

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "modality": args.modality,
            "val_dice": best_dice,
            "config": cfg
        }, checkpoint)

        print("[SAVED] Best model:", checkpoint)

print("\n===== TRAINING COMPLETED =====")
print("Best validation Dice:", best_dice)
print("Total training time (min):",
      (time.time() - start) / 60)
print("Checkpoint:", checkpoint)
