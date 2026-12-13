"""Patient-level train/val/test pipeline for U-Net Brain Tumor MRI Segmentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from model import IMG_SIZE, bce_dice_loss, build_unet, dice_coef, iou_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net on LGG MRI Segmentation.")
    parser.add_argument("--data_dir", type=Path, required=True, help="Root folder containing patient directories.")
    parser.add_argument("--output_dir", type=Path, default=Path("models"))
    parser.add_argument("--assets_dir", type=Path, default=Path("assets"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def collect_pairs(data_dir: Path) -> dict[str, list[tuple[Path, Path]]]:
    """Group (mri_path, mask_path) pairs by patient folder to prevent slice leakage."""
    by_patient: dict[str, list[tuple[Path, Path]]] = {}
    for mask_path in sorted(data_dir.rglob("*_mask.tif")):
        img_path = Path(str(mask_path).replace("_mask.tif", ".tif"))
        if img_path.exists():
            patient_id = mask_path.parent.name
            by_patient.setdefault(patient_id, []).append((img_path, mask_path))
    return by_patient


def load_pairs(pairs: list[tuple[Path, Path]]) -> tuple[np.ndarray, np.ndarray]:
    images, masks = [], []
    for img_path, mask_path in pairs:
        img = Image.open(img_path).convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
        mask = Image.open(mask_path).convert("L").resize(IMG_SIZE, Image.Resampling.NEAREST)
        images.append(np.asarray(img, dtype=np.float32) / 255.0)
        mask_arr = (np.asarray(mask, dtype=np.float32) > 127.0).astype(np.float32)
        masks.append(mask_arr[..., np.newaxis])
    return np.stack(images), np.stack(masks)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)

    by_patient = collect_pairs(args.data_dir)
    patients = sorted(by_patient.keys())
    train_pts, temp_pts = train_test_split(patients, test_size=0.25, random_state=args.seed)
    val_pts, test_pts = train_test_split(temp_pts, test_size=0.50, random_state=args.seed)

    train_pairs = [p for pt in train_pts for p in by_patient[pt]]
    val_pairs = [p for pt in val_pts for p in by_patient[pt]]
    test_pairs = [p for pt in test_pts for p in by_patient[pt]]

    X_train, y_train = load_pairs(train_pairs)
    X_val, y_val = load_pairs(val_pairs)
    X_test, y_test = load_pairs(test_pairs)

    model = build_unet(input_shape=(*IMG_SIZE, 3))
    model.compile(optimizer=Adam(args.lr), loss=bce_dice_loss, metrics=[dice_coef, iou_score])

    ckpt_path = args.output_dir / "unet_best_ckpt.keras"
    callbacks = [
        EarlyStopping(monitor="val_dice_coef", mode="max", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_dice_coef", mode="max", factor=0.5, patience=3, min_lr=1e-6),
        ModelCheckpoint(filepath=str(ckpt_path), monitor="val_dice_coef", mode="max", save_best_only=True),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    test_loss, test_dice, test_iou = model.evaluate(X_test, y_test, verbose=1)
    metrics = {
        "test_slices": int(len(X_test)),
        "test_loss": round(float(test_loss), 4),
        "test_dice": round(float(test_dice), 4),
        "test_iou": round(float(test_iou), 4),
    }
    print(json.dumps(metrics, indent=2))
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Save lightweight inference-only model (<10 MB)
    final_path = args.output_dir / "unet_brain_tumor.keras"
    model.save(final_path, include_optimizer=False)
    print(f"Saved inference model to {final_path}")

    # Plot training curves
    epochs = range(1, len(history.history["dice_coef"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history.history["dice_coef"], "bo-", label="Train Dice")
    axes[0].plot(epochs, history.history["val_dice_coef"], "rs-", label="Val Dice")
    axes[0].set_title("Training & Validation Dice Coefficient")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Dice")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(epochs, history.history["loss"], "bo-", label="Train Loss")
    axes[1].plot(epochs, history.history["val_loss"], "rs-", label="Val Loss")
    axes[1].set_title("Training & Validation BCE+Dice Loss")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(args.assets_dir / "training_curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
