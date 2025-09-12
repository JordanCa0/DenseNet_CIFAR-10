#!/usr/bin/env python3
"""
DenseNet-121 feature extraction on CIFAR-10 + scikit-learn classifier
Outputs common metrics:
- Accuracy (top-1)
- Precision/Recall/F1 (per class, macro/micro/weighted)
- Top-5 accuracy
- Log loss
- Macro ROC-AUC (OvR)

Example:
  Windows
python cifar10_densenet_metrics.py --batch-size 256 --num-workers 4 --cache features_cifar10.npz --ouics.py --batch-sit metrics.txt

Mac: 
python3 cifar10_densenet_metrics.py \
  --batch-size 256 \
  --num-workers 4 \
  --cache features_cifar10.npz \
  --out metrics.txt

"""

import argparse, os, time, numpy as np, torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision as tv
from torchvision import transforms
from torchvision.models import densenet121, DenseNet121_Weights

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    top_k_accuracy_score,
    log_loss,
    roc_auc_score,
)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ----------------------
# Utilities
# ----------------------
def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_loaders(data_root: str, batch_size: int, num_workers: int, device: torch.device):
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD  = (0.229, 0.224, 0.225)

    transform_train = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    transform_test = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = tv.datasets.CIFAR10(root=data_root, train=True,  download=True, transform=transform_train)
    test_ds  = tv.datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform_test)

    pin = (device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=max(2*batch_size, 512), shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader

def build_feature_extractor(device: torch.device):
    base = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    for p in base.parameters():
        p.requires_grad = False  # freeze backbone
    base.classifier = nn.Identity()   # output 1024-dim features
    base.eval().to(device)
    return base

@torch.no_grad()
def extract_features(backbone: nn.Module, loader: DataLoader, device: torch.device):
    feats, labels = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        f = backbone(xb)              # [B, 1024]
        feats.append(f.float().cpu())
        labels.append(yb)
    X = torch.cat(feats).numpy()
    y = torch.cat(labels).numpy()
    return X, y

def maybe_load_cached(cache_path: str):
    if cache_path and os.path.exists(cache_path):
        data = np.load(cache_path)
        return data["train_X"], data["train_y"], data["test_X"], data["test_y"]
    return None

def maybe_save_cached(cache_path: str, train_X, train_y, test_X, test_y):
    if cache_path:
        np.savez_compressed(cache_path, train_X=train_X, train_y=train_y, test_X=test_X, test_y=test_y)

# ----------------------
# Main
# ----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache", type=str, default="", help="Optional .npz cache path for features")
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for LogisticRegression")
    parser.add_argument("--out", type=str, default="", help="Optional path to save a text metrics report")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Using device: {device}")

    cached = maybe_load_cached(args.cache)
    if cached:
        print(f"[Info] Loaded cached features from {args.cache}")
        train_X, train_y, test_X, test_y = cached
    else:
        train_loader, test_loader = build_loaders(args.data_root, args.batch_size, args.num_workers, device)
        backbone = build_feature_extractor(device)

        t0 = time.time()
        print("[Info] Extracting train features...")
        train_X, train_y = extract_features(backbone, train_loader, device)
        print("[Info] Extracting test features...")
        test_X, test_y   = extract_features(backbone, test_loader, device)
        print(f"[Info] Feature extraction done in {time.time()-t0:.1f}s. Shapes: train {train_X.shape}, test {test_X.shape}")

        maybe_save_cached(args.cache, train_X, train_y, test_X, test_y)
        if args.cache:
            print(f"[Info] Saved features to {args.cache}")

    # ----------------------
    # Train scikit-learn classifier (probabilities needed for some metrics)
    # ----------------------
    print("[Info] Training LogisticRegression (lbfgs, multi_class=auto)")
    clf = LogisticRegression(
        max_iter=args.max_iter,
        n_jobs=-1,
        C=args.C,
        solver="lbfgs",
        multi_class="auto",
        verbose=0,
    )
    clf.fit(train_X, train_y)

    # Predictions & probabilities
    pred = clf.predict(test_X)
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(test_X)
    else:
        # Fallback: uniform probs for API completeness (should not happen with LogisticRegression)
        proba = np.full((len(test_y), len(CIFAR10_CLASSES)), 1.0/len(CIFAR10_CLASSES), dtype=np.float64)

    # ----------------------
    # Metrics
    # ----------------------
    acc = accuracy_score(test_y, pred)
    p_micro, r_micro, f_micro, _ = precision_recall_fscore_support(test_y, pred, average="micro", zero_division=0)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(test_y, pred, average="macro", zero_division=0)
    p_weight, r_weight, f_weight, _ = precision_recall_fscore_support(test_y, pred, average="weighted", zero_division=0)
    p_cls, r_cls, f_cls, support_cls = precision_recall_fscore_support(test_y, pred, average=None, zero_division=0)

    # Top-5 accuracy (with probabilities)
    top5 = top_k_accuracy_score(test_y, proba, k=5, labels=list(range(10)))

    # Log loss
    ll = log_loss(test_y, proba, labels=list(range(10)))

    # Macro ROC-AUC (OvR); requires probabilities
    try:
        rocauc_macro_ovr = roc_auc_score(test_y, proba, multi_class="ovr", average="macro")
    except Exception as e:
        rocauc_macro_ovr = float("nan")

    # Text report
    report_lines = []
    report_lines.append("[DenseNet-121 (frozen) + LogisticRegression on CIFAR-10]")
    report_lines.append(f"Test samples: {len(test_y)}")
    report_lines.append("")
    report_lines.append(f"Top-1 Accuracy : {acc:.4f}")
    report_lines.append(f"Top-5 Accuracy : {top5:.4f}")
    report_lines.append(f"Log Loss       : {ll:.4f}")
    report_lines.append(f"Macro ROC-AUC (OvR): {rocauc_macro_ovr:.4f}")
    report_lines.append("")
    report_lines.append("Averages:")
    report_lines.append(f"  Micro  P/R/F1: {p_micro:.4f} / {r_micro:.4f} / {f_micro:.4f}")
    report_lines.append(f"  Macro  P/R/F1: {p_macro:.4f} / {r_macro:.4f} / {f_macro:.4f}")
    report_lines.append(f"  Weight P/R/F1: {p_weight:.4f} / {r_weight:.4f} / {f_weight:.4f}")
    report_lines.append("")
    report_lines.append("Per-class precision/recall/F1/support:")
    for i, name in enumerate(CIFAR10_CLASSES):
        report_lines.append(f"  {name:11s} : P {p_cls[i]:.4f}  R {r_cls[i]:.4f}  F1 {f_cls[i]:.4f}  (n={support_cls[i]})")
    report_lines.append("")
    report_lines.append("Scikit-learn classification_report:")
    report_lines.append(classification_report(test_y, pred, target_names=CIFAR10_CLASSES, digits=4))

    report_text = "\n".join(report_lines)
    print(report_text)

    if args.out:
        with open(args.out, "w") as f:
            f.write(report_text)
        print(f"\n[Info] Metrics written to {args.out}")

if __name__ == "__main__":
    main()
