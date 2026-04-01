import os
import random
import copy
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageEnhance

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms, models

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =========================================================
# Config
# =========================================================
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 1e-4
NUM_WORKERS = 4

YALEB_ROOT = r"F:\JHU\26Spring\Deep learning\Project\Code\cropped"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# Utils
# =========================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in [".pgm", ".png", ".jpg", ".jpeg", ".bmp"]


# =========================================================
# Illumination transforms
# =========================================================
class HistogramEqualization:
    def __call__(self, img: Image.Image) -> Image.Image:
        gray = ImageOps.grayscale(img)
        eq = ImageOps.equalize(gray)
        return eq.convert("RGB")


class ExtremeIlluminationTransform:
    def __init__(self, brightness_range=(0.3, 1.8), contrast_range=(0.6, 1.4)):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def __call__(self, img: Image.Image) -> Image.Image:
        brightness_factor = random.uniform(*self.brightness_range)
        contrast_factor = random.uniform(*self.contrast_range)

        img = ImageEnhance.Brightness(img).enhance(brightness_factor)
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)
        return img


def get_transform(use_augmentation=False, use_normalization=False, extreme_eval=False):
    tfms = []

    if extreme_eval:
        tfms.append(ExtremeIlluminationTransform())

    if use_augmentation:
        tfms.append(transforms.ColorJitter(brightness=0.5, contrast=0.3))

    if use_normalization:
        tfms.append(HistogramEqualization())

    tfms.extend([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return transforms.Compose(tfms)


# =========================================================
# YaleB dataset
# =========================================================
def build_yaleb_splits(root_dir, train_ratio=0.6, val_ratio=0.2):
    """
    Split per identity.
    Returns:
        train_samples, val_samples, test_samples, class_names
    Each sample is (image_path, label_idx)
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"YaleB root not found: {root_dir}")

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]

    train_samples = []
    val_samples = []
    test_samples = []

    for label_idx, class_dir in enumerate(class_dirs):
        images = sorted([p for p in class_dir.iterdir() if p.is_file() and is_image_file(p)])

        if len(images) < 5:
            print(f"Warning: {class_dir.name} has too few images, skipping.")
            continue

        random.shuffle(images)

        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        if n_test <= 0:
            n_test = 1
            n_train = max(n_train - 1, 1)

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        # Make sure val/test are not empty
        if len(val_imgs) == 0 and len(test_imgs) > 1:
            val_imgs = [test_imgs.pop(0)]
        if len(test_imgs) == 0 and len(val_imgs) > 1:
            test_imgs = [val_imgs.pop(0)]

        train_samples.extend([(str(p), label_idx) for p in train_imgs])
        val_samples.extend([(str(p), label_idx) for p in val_imgs])
        test_samples.extend([(str(p), label_idx) for p in test_imgs])

    return train_samples, val_samples, test_samples, class_names


class YaleBDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # YaleB is .pgm grayscale; convert to RGB for ResNet
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, label


def build_loaders(train_samples, val_samples, test_samples,
                  use_augmentation=False, use_normalization=False):
    train_dataset = YaleBDataset(
        train_samples,
        transform=get_transform(
            use_augmentation=use_augmentation,
            use_normalization=use_normalization,
            extreme_eval=False
        )
    )

    val_dataset = YaleBDataset(
        val_samples,
        transform=get_transform(
            use_augmentation=False,
            use_normalization=use_normalization,
            extreme_eval=False
        )
    )

    test_dataset = YaleBDataset(
        test_samples,
        transform=get_transform(
            use_augmentation=False,
            use_normalization=use_normalization,
            extreme_eval=False
        )
    )

    extreme_test_dataset = YaleBDataset(
        test_samples,
        transform=get_transform(
            use_augmentation=False,
            use_normalization=use_normalization,
            extreme_eval=True
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    extreme_test_loader = DataLoader(
        extreme_test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, extreme_test_loader


# =========================================================
# Model 1: ResNet-18 classifier
# =========================================================
def build_resnet18_classifier(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model.to(DEVICE)


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_classifier(model, loader, criterion=None):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        if criterion is not None:
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    return {
        "loss": total_loss / total if criterion is not None else None,
        "accuracy": correct / total,
        "preds": np.array(all_preds),
        "labels": np.array(all_labels),
    }


def train_resnet18(train_loader, val_loader, num_classes):
    model = build_resnet18_classifier(num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_state = None
    best_val_acc = -1.0

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_metrics = evaluate_classifier(model, val_loader, criterion)

        print(
            f"[ResNet18] Epoch {epoch+1}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


# =========================================================
# Model 2: ResNet features + SVM
# =========================================================
def build_feature_extractor():
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    modules = list(backbone.children())[:-1]
    feature_extractor = nn.Sequential(*modules).to(DEVICE)
    feature_extractor.eval()
    return feature_extractor


@torch.no_grad()
def extract_features(feature_extractor, loader):
    all_features = []
    all_labels = []

    for images, labels in loader:
        images = images.to(DEVICE)
        features = feature_extractor(images)
        features = features.flatten(start_dim=1)

        all_features.append(features.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)


def train_resnet_svm(train_loader):
    feature_extractor = build_feature_extractor()
    train_features, train_labels = extract_features(feature_extractor, train_loader)

    svm = SVC(kernel="rbf", C=10.0, gamma="scale")
    svm.fit(train_features, train_labels)

    return feature_extractor, svm


def evaluate_resnet_svm(feature_extractor, svm, loader):
    features, labels = extract_features(feature_extractor, loader)
    preds = svm.predict(features)

    return {
        "accuracy": accuracy_score(labels, preds),
        "preds": preds,
        "labels": labels,
    }


# =========================================================
# Report
# =========================================================
def print_report(name, labels, preds, class_names):
    print(f"\n===== {name} =====")
    print(f"Accuracy: {accuracy_score(labels, preds):.4f}")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(labels, preds))


def robustness_drop(normal_acc, extreme_acc):
    return normal_acc - extreme_acc


# =========================================================
# Main
# =========================================================
def main():
    set_seed(SEED)

    print("Using device:", DEVICE)

    train_samples, val_samples, test_samples, class_names = build_yaleb_splits(
        YALEB_ROOT,
        train_ratio=0.6,
        val_ratio=0.2
    )

    print(f"Number of classes: {len(class_names)}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Val samples: {len(val_samples)}")
    print(f"Test samples: {len(test_samples)}")

    # -----------------------------------------------------
    # Experiment settings
    # -----------------------------------------------------
    use_augmentation = True
    use_normalization = True

    train_loader, val_loader, test_loader, extreme_test_loader = build_loaders(
        train_samples,
        val_samples,
        test_samples,
        use_augmentation=use_augmentation,
        use_normalization=use_normalization
    )

    # -----------------------------------------------------
    # Model 1: ResNet-18
    # -----------------------------------------------------
    print("\n==============================")
    print("Training Model 1: ResNet-18")
    print("==============================")
    resnet_model = train_resnet18(train_loader, val_loader, len(class_names))

    resnet_test = evaluate_classifier(resnet_model, test_loader)
    resnet_extreme = evaluate_classifier(resnet_model, extreme_test_loader)

    print_report(
        "ResNet-18 on YaleB Test",
        resnet_test["labels"],
        resnet_test["preds"],
        class_names
    )

    print(f"\n[ResNet-18] Normal Accuracy: {resnet_test['accuracy']:.4f}")
    print(f"[ResNet-18] Extreme Illumination Accuracy: {resnet_extreme['accuracy']:.4f}")
    print(f"[ResNet-18] Robustness Drop: {robustness_drop(resnet_test['accuracy'], resnet_extreme['accuracy']):.4f}")

    # -----------------------------------------------------
    # Model 2: ResNet features + SVM
    # -----------------------------------------------------
    print("\n==============================")
    print("Training Model 2: ResNet Features + SVM")
    print("==============================")
    feature_extractor, svm_model = train_resnet_svm(train_loader)

    svm_test = evaluate_resnet_svm(feature_extractor, svm_model, test_loader)
    svm_extreme = evaluate_resnet_svm(feature_extractor, svm_model, extreme_test_loader)

    print_report(
        "ResNet Features + SVM on YaleB Test",
        svm_test["labels"],
        svm_test["preds"],
        class_names
    )

    print(f"\n[ResNet+SVM] Normal Accuracy: {svm_test['accuracy']:.4f}")
    print(f"[ResNet+SVM] Extreme Illumination Accuracy: {svm_extreme['accuracy']:.4f}")
    print(f"[ResNet+SVM] Robustness Drop: {robustness_drop(svm_test['accuracy'], svm_extreme['accuracy']):.4f}")

    print("\n==============================")
    print("Final Summary")
    print("==============================")
    print(f"ResNet-18 Normal: {resnet_test['accuracy']:.4f}")
    print(f"ResNet-18 Extreme: {resnet_extreme['accuracy']:.4f}")
    print(f"ResNet-18 Drop: {robustness_drop(resnet_test['accuracy'], resnet_extreme['accuracy']):.4f}")

    print(f"ResNet+SVM Normal: {svm_test['accuracy']:.4f}")
    print(f"ResNet+SVM Extreme: {svm_extreme['accuracy']:.4f}")
    print(f"ResNet+SVM Drop: {robustness_drop(svm_test['accuracy'], svm_extreme['accuracy']):.4f}")


if __name__ == "__main__":
    main()