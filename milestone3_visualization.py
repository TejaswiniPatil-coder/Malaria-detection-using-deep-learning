"""
MILESTONE 3: Data Visualization
=================================
- Plot sample cell images from each class
- Class distribution bar chart
- Training history curves (loss & accuracy)
- Confusion matrix
"""

import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix

CLASSES    = ["Parasitized", "Uninfected"]
DATASET_DIR = "dataset"
OUTPUT_DIR  = "visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Sample Images ───────────────────────────────────────────────────────────
def plot_samples():
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.suptitle("Sample Malaria Cell Images", fontsize=16, fontweight="bold")
    for row, cls in enumerate(CLASSES):
        cls_dir = os.path.join(DATASET_DIR, cls)
        files = [f for f in os.listdir(cls_dir) if f.endswith('.png')][:5]
        for col, fname in enumerate(files):
            img = np.array(Image.open(os.path.join(cls_dir, fname)).convert("RGB"))
            axes[row, col].imshow(img)
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_title(cls, fontsize=12, fontweight="bold", loc="left", pad=8)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "sample_images.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [✓] Sample images → {path}")

# ── 2. Class Distribution ──────────────────────────────────────────────────────
def plot_distribution():
    counts = {}
    for cls in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, cls)
        counts[cls] = len([f for f in os.listdir(cls_dir) if f.endswith('.png')])
    
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#E74C3C", "#2ECC71"]
    bars = ax.bar(list(counts.keys()), list(counts.values()), color=colors, edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, counts.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, str(val), ha="center", fontsize=13, fontweight="bold")
    ax.set_title("Class Distribution", fontsize=15, fontweight="bold")
    ax.set_ylabel("Number of Images")
    ax.set_ylim(0, max(counts.values()) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "class_distribution.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [✓] Class distribution → {path}")

# ── 3. Training History ────────────────────────────────────────────────────────
def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["accuracy"]) + 1)
    
    ax1.plot(epochs, history["accuracy"],     "b-o", label="Train Acc",  linewidth=2)
    ax1.plot(epochs, history["val_accuracy"], "r-o", label="Val Acc",    linewidth=2)
    ax1.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["loss"],         "b-o", label="Train Loss", linewidth=2)
    ax2.plot(epochs, history["val_loss"],     "r-o", label="Val Loss",   linewidth=2)
    ax2.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.suptitle("Training History", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "training_history.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [✓] Training history → {path}")

# ── 4. Confusion Matrix ────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES,
                linewidths=0.5, ax=ax, annot_kws={"size": 15})
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [✓] Confusion matrix → {path}")

def visualize_all(history=None, y_true=None, y_pred=None):
    print("="*60)
    print("  MILESTONE 3: Data Visualization")
    print("="*60)
    plot_samples()
    plot_distribution()
    if history: plot_history(history)
    if y_true is not None and y_pred is not None:
        plot_confusion_matrix(y_true, y_pred)
    print(f"[DONE] All plots saved to ./{OUTPUT_DIR}/\n")

if __name__ == "__main__":
    visualize_all()
