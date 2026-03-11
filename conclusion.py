"""
CONCLUSION: Malaria Detection using Deep Learning
===================================================
Summarises the full project pipeline, prints metrics,
and generates a final summary report.

Run: python conclusion.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Config ─────────────────────────────────────────────────────────────────
MODEL_DIR     = "models"
PROCESSED_DIR = "processed"
VIZ_DIR       = "visualizations"
os.makedirs(VIZ_DIR, exist_ok=True)

# ── Load metrics ─────────────────────────────────────────────────────────────

def load_metrics():
    path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_meta():
    path = os.path.join(PROCESSED_DIR, "meta.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

# ── Summary plot ─────────────────────────────────────────────────────────────

def generate_summary_figure(metrics, meta):
    fig = plt.figure(figsize=(14, 8), facecolor="#0f1117")
    fig.suptitle("Malaria Detection — Project Summary",
                 fontsize=18, fontweight="bold", color="white", y=0.97)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    axes_bg = "#1a1a2e"
    text_col = "#e0e0e0"
    accent   = "#e74c3c"

    # ── 1. Pipeline steps ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor(axes_bg)
    steps = [
        "1. Dataset\nCollection",
        "2. Pre-\nprocessing",
        "3. Data\nVisualization",
        "4. Model\nTraining",
        "5. Save\nModel",
        "6. Web\nApp",
    ]
    colors = ["#3498db","#9b59b6","#f39c12","#e74c3c","#1abc9c","#2ecc71"]
    for i, (step, col) in enumerate(zip(steps, colors)):
        x = i / (len(steps)-1)
        ax1.scatter(x, 0.5, s=500, color=col, zorder=3)
        ax1.text(x, 0.5, str(i+1), ha="center", va="center",
                 fontsize=9, fontweight="bold", color="white", zorder=4)
        ax1.text(x, 0.1, step, ha="center", va="top",
                 fontsize=8, color=text_col)
        if i < len(steps)-1:
            ax1.annotate("", xy=((i+1)/(len(steps)-1)-0.02, 0.5),
                         xytext=(i/(len(steps)-1)+0.02, 0.5),
                         arrowprops=dict(arrowstyle="->", color="#555"))
    ax1.set_xlim(-0.1, 1.1); ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("Project Pipeline", color=text_col, fontsize=11, pad=8)

    # ── 2. Key metrics ───────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor(axes_bg)
    ax2.axis("off")
    ax2.set_title("Key Metrics", color=text_col, fontsize=11)

    if metrics:
        metric_items = [
            ("Test Accuracy", f"{metrics['test_accuracy']*100:.2f}%"),
            ("Test Loss",     f"{metrics['test_loss']:.4f}"),
            ("Epochs",        str(metrics.get("epochs_trained", "—"))),
            ("Input Size",    "64×64×3"),
            ("Classes",       "2 (Para / Uninf)"),
        ]
    else:
        metric_items = [
            ("Test Accuracy", "Run training"),
            ("Model",         "CNN (3-block)"),
            ("Input Size",    "64×64×3"),
            ("Classes",       "2"),
            ("Framework",     "TensorFlow"),
        ]

    for i, (k, v) in enumerate(metric_items):
        y = 0.88 - i*0.18
        ax2.text(0.05, y, k+":", color="#aaa", fontsize=9, transform=ax2.transAxes)
        ax2.text(0.98, y, v,    color=accent, fontsize=10, fontweight="bold",
                 ha="right", transform=ax2.transAxes)

    # ── 3. Architecture diagram ──────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_facecolor(axes_bg)
    ax3.axis("off")
    ax3.set_title("CNN Architecture", color=text_col, fontsize=11, pad=8)

    layers_info = [
        ("Input\n64×64×3", "#3498db"),
        ("Conv2D(32)\nBN+ReLU", "#9b59b6"),
        ("Conv2D(32)\nMaxPool\nDrop(0.25)", "#8e44ad"),
        ("Conv2D(64)\nBN+ReLU", "#e67e22"),
        ("Conv2D(64)\nMaxPool\nDrop(0.25)", "#d35400"),
        ("Conv2D(128)\nBN+ReLU\nGAP", "#e74c3c"),
        ("Dense(256)\nDrop(0.5)", "#1abc9c"),
        ("Softmax\n2 classes", "#2ecc71"),
    ]

    for i, (lbl, col) in enumerate(layers_info):
        x = i / (len(layers_info)-1)
        rect = plt.Rectangle((x-0.055, 0.2), 0.11, 0.55,
                              color=col, alpha=0.7, transform=ax3.transAxes,
                              clip_on=False, zorder=2)
        ax3.add_patch(rect)
        ax3.text(x, 0.47, lbl, ha="center", va="center", fontsize=7.5,
                 color="white", fontweight="bold", transform=ax3.transAxes, zorder=3)
        if i < len(layers_info)-1:
            ax3.annotate("", xy=((i+1)/(len(layers_info)-1)-0.06, 0.47),
                         xytext=(i/(len(layers_info)-1)+0.06, 0.47),
                         xycoords="axes fraction",
                         arrowprops=dict(arrowstyle="->", color="#777", lw=1.5))

    path = os.path.join(VIZ_DIR, "09_project_summary.png")
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    print(f"  Saved: {path}")
    return path

# ── Console report ────────────────────────────────────────────────────────────

def print_conclusion(metrics, meta):
    print("\n" + "="*65)
    print("  CONCLUSION: Malaria Detection using Deep Learning")
    print("="*65)
    print("""
PROBLEM STATEMENT
  Malaria is a life-threatening disease affecting millions globally.
  Manual microscopic examination of blood smears is time-consuming
  and requires expert training.  Deep learning can automate this.

APPROACH
  • Dataset  : NIH Malaria Cell Images (~27,558 images, balanced)
  • Model    : Custom 3-block CNN with Batch Normalization & Dropout
  • Training : Adam optimiser, early-stopping, LR-reduction on plateau
  • Augmentation: horizontal/vertical flip, brightness, Gaussian noise

RESULTS""")

    if metrics:
        print(f"  Test Accuracy : {metrics['test_accuracy']*100:.2f}%")
        print(f"  Test Loss     : {metrics['test_loss']:.4f}")
        print(f"  Epochs run    : {metrics.get('epochs_trained','—')}")
    else:
        print("  (Run project_flow_training.py to see test metrics)")

    print("""
DELIVERABLES
  ✅  milestone1_dataset_collection.py  — Data acquisition
  ✅  milestone2_preprocessing.py       — Preprocessing + augmentation
  ✅  milestone3_visualization.py       — EDA plots
  ✅  project_flow_training.py          — CNN training + evaluation
  ✅  milestone4_save_model.py          — Multi-format model export
  ✅  milestone5_app.py                 — Flask web application

DEPLOYMENT
  Start the web app with:
      python milestone5_app.py
  Then open: http://127.0.0.1:5000

FUTURE IMPROVEMENTS
  • Use transfer learning (MobileNetV2 / EfficientNet) for higher accuracy
  • Train on full 27,558 image NIH dataset
  • Add Grad-CAM visualisations for explainability
  • Deploy to cloud (Heroku / GCP / AWS)
  • Mobile deployment via TFLite
""")
    print("="*65)

# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    metrics = load_metrics()
    meta    = load_meta()

    generate_summary_figure(metrics, meta)
    print_conclusion(metrics, meta)

    print("\n✅  Conclusion Complete — Summary figure → visualizations/09_project_summary.png")
