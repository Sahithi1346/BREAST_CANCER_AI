"""
Train a Transfer Learning (EfficientNet-B0) classifier on the BUSI Ultrasound dataset.
Excludes ground-truth mask files (*_mask*.png), handles class imbalance with
weighted CrossEntropyLoss, uses differential learning rates, and saves the best
checkpoint by validation Macro F1.
"""

import json
import os
import shutil
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from backend.preprocess import preprocess_ultrasound

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUSI_DIR = os.path.join(BASE_DIR, "data", "Dataset_BUSI_with_GT")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "backend", "artifacts")
SAMPLES_DIR = os.path.join(ARTIFACTS_DIR, "sample_ultrasounds")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

CLASSES = ["normal", "benign", "malignant"]
IMG_SIZE = 224
BATCH_SIZE = 24
EPOCHS = 7


class BUSIDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def collect_images():
    paths, labels = [], []
    for label_idx, cls_name in enumerate(CLASSES):
        cls_dir = os.path.join(BUSI_DIR, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")) and "mask" not in fname.lower():
                paths.append(os.path.join(cls_dir, fname))
                labels.append(label_idx)
    return paths, labels


def extract_lesion_crop(img_path: str):
    """Extract a padded crop around the ground-truth tumor mask if available."""
    stem, ext = os.path.splitext(img_path)
    mask_path = f"{stem}_mask{ext}"
    if not os.path.exists(mask_path):
        return None
    mask_arr = np.array(Image.open(mask_path).convert("L"))
    ys, xs = np.where(mask_arr > 0)
    if len(xs) < 20 or len(ys) < 20:
        return None
    h, w = mask_arr.shape[:2]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    pad_x = max(16, int((x2 - x1) * 0.4))
    pad_y = max(16, int((y2 - y1) * 0.4))
    crop_box = (max(0, x1 - pad_x), max(0, y1 - pad_y), min(w, x2 + pad_x), min(h, y2 + pad_y))
    raw_crop = Image.open(img_path).convert("RGB").crop(crop_box)
    return preprocess_ultrasound(raw_crop).resize((IMG_SIZE, IMG_SIZE))


def build_model(num_classes: int = 3):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, num_classes),
    )
    return model


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, labels = collect_images()
    print(f"Preloading {len(paths)} ultrasound images with CLAHE normalization on {device}...", flush=True)
    images = [preprocess_ultrasound(Image.open(p)).resize((IMG_SIZE, IMG_SIZE)) for p in paths]
    print("Preloading complete! Splitting & building ResNet18...", flush=True)

    indices = np.arange(len(images))
    tr_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=labels
    )
    X_train = [images[i] for i in tr_idx]
    y_train = [labels[i] for i in tr_idx]

    # Add padded tumor-mask crops for training images (never touching validation split)
    lesion_crops = 0
    for i in tr_idx:
        if labels[i] in (1, 2):  # benign or malignant
            crop_img = extract_lesion_crop(paths[i])
            if crop_img is not None:
                X_train.append(crop_img)
                y_train.append(labels[i])
                lesion_crops += 1
    print(f"Added {lesion_crops} lesion-mask crops -> total train samples: {len(X_train)}", flush=True)

    X_val = [images[i] for i in val_idx]
    y_val = [labels[i] for i in val_idx]
    X_val_paths = [paths[i] for i in val_idx]

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.45, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(18),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.35, scale=(0.02, 0.12)),
        ]
    )

    val_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_loader = DataLoader(
        BUSIDataset(X_train, y_train, train_tf), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        BUSIDataset(X_val, y_val, val_tf), batch_size=BATCH_SIZE, shuffle=False
    )

    counts = np.bincount(y_train, minlength=len(CLASSES))
    weights = len(y_train) / (len(CLASSES) * counts.astype(np.float32))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = build_model(len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    # Differential learning rate: gentle fine-tuning on pretrained backbone, faster on classifier
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.5e-4},
            {"params": model.fc.parameters(), "lr": 6e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        scheduler.step()
        train_loss /= len(X_train)

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(device)
                outputs = model(imgs)
                # Test-time augmentation (original + horizontal flip)
                outputs_flip = model(torch.flip(imgs, dims=[3]))
                probs = (torch.softmax(outputs, dim=1) + torch.softmax(outputs_flip, dim=1)) / 2.0
                preds = probs.argmax(dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(lbls.numpy())

        val_acc = float(accuracy_score(val_targets, val_preds))
        val_f1 = float(f1_score(val_targets, val_preds, average="macro"))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        print(
            f"Epoch {epoch}/{EPOCHS} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(ARTIFACTS_DIR, "ultrasound_resnet18.pth"))

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    final_preds, final_targets = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            outputs_flip = model(torch.flip(imgs, dims=[3]))
            probs = (torch.softmax(outputs, dim=1) + torch.softmax(outputs_flip, dim=1)) / 2.0
            final_preds.extend(probs.argmax(dim=1).cpu().numpy())
            final_targets.extend(lbls.numpy())

    final_acc = float(accuracy_score(final_targets, final_preds))
    final_f1 = float(f1_score(final_targets, final_preds, average="macro"))
    cm = confusion_matrix(final_targets, final_preds).tolist()
    report = classification_report(
        final_targets, final_preds, target_names=CLASSES, output_dict=True
    )

    torch.save(best_state, os.path.join(ARTIFACTS_DIR, "ultrasound_resnet18.pth"))

    sample_files = {}
    for cls_idx, cls_name in enumerate(CLASSES):
        for p, lbl in zip(X_val_paths, y_val):
            if lbl == cls_idx:
                dest_name = f"sample_{cls_name}.png"
                shutil.copyfile(p, os.path.join(SAMPLES_DIR, dest_name))
                sample_files[cls_name] = dest_name
                break

    metadata = {
        "architecture": "ResNet18 (Transfer Learning)",
        "model_file": "ultrasound_resnet18.pth",
        "classes": CLASSES,
        "total_images": len(paths),
        "train_images": len(X_train),
        "val_images": len(X_val),
        "val_accuracy": round(final_acc, 4),
        "val_macro_f1": round(final_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "history": history,
        "sample_files": sample_files,
    }
    with open(os.path.join(ARTIFACTS_DIR, "ultrasound_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved ResNet18 checkpoint. Val Accuracy: {final_acc:.4f}, Macro F1: {final_f1:.4f}")


if __name__ == "__main__":
    main()
