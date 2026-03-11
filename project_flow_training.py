"""
Project Flow: Model Training (CNN)
====================================
- Builds a custom CNN with:
    Conv → BN → Pool → Dropout  (×3 blocks)
    Dense → Dropout → Softmax
- Trains using processed .npy data
- Evaluates on test set
- Saves training history plots

Run: python project_flow_training.py
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc)
import seaborn as sns

# ── Config ─────────────────────────────────────────────────────────────────
PROCESSED_DIR = "processed"
MODEL_DIR     = "models"
VIZ_DIR       = "visualizations"
EPOCHS        = 20
BATCH_SIZE    = 32
LEARNING_RATE = 1e-3
RANDOM_STATE  = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ── Load data ───────────────────────────────────────────────────────────────

def load_data():
    print("[INFO] Loading processed data …")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    X_val   = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    y_val   = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    X_test  = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    print(f"  Train {X_train.shape}  Val {X_val.shape}  Test {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test

# ── Build CNN ───────────────────────────────────────────────────────────────

def build_model(input_shape=(64, 64, 3), num_classes=2):
    inp = layers.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(32, 3, padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, 3, padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.4)(x)

    # Dense head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ── Training callbacks ───────────────────────────────────────────────────────

def get_callbacks():
    return [
        callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6,
                                    monitor="val_loss", verbose=1),
        callbacks.ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, "best_model.keras"),
            save_best_only=True, monitor="val_accuracy", verbose=1)
    ]

# ── Plots ────────────────────────────────────────────────────────────────────

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    axes[0].plot(history.history["accuracy"],   label="Train", color="#3498db")
    axes[0].plot(history.history["val_accuracy"], label="Val", color="#e74c3c")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["loss"],     label="Train", color="#3498db")
    axes[1].plot(history.history["val_loss"], label="Val",   color="#e74c3c")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, "06_training_history.png"), dpi=120)
    plt.close()
    print("  Saved: visualizations/06_training_history.png")


def plot_confusion_matrix(y_true, y_pred, categories):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=categories, yticklabels=categories, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, "07_confusion_matrix.png"), dpi=120)
    plt.close()
    print("  Saved: visualizations/07_confusion_matrix.png")


def plot_roc_curve(y_true, y_proba):
    fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#3498db", lw=2,
             label=f"ROC (AUC = {roc_auc:.4f})")
    plt.plot([0,1],[0,1], "k--", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve", fontsize=13, fontweight="bold")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, "08_roc_curve.png"), dpi=120)
    plt.close()
    print("  Saved: visualizations/08_roc_curve.png")

# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    with open(os.path.join(PROCESSED_DIR, "meta.json")) as f:
        meta = json.load(f)
    categories = meta["categories"]

    print("\n[INFO] Building CNN model …")
    model = build_model(input_shape=X_train.shape[1:])
    model.summary()

    print(f"\n[INFO] Training for up to {EPOCHS} epochs …")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=1
    )

    print("\n[INFO] Evaluating on test set …")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Loss    : {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

    y_proba = model.predict(X_test, verbose=0)
    y_pred  = np.argmax(y_proba, axis=1)

    print("\n[INFO] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=categories))

    print("\n[INFO] Generating evaluation plots …")
    plot_history(history)
    plot_confusion_matrix(y_test, y_pred, categories)
    plot_roc_curve(y_test, y_proba)

    # Save metrics
    metrics = {
        "test_loss":     float(test_loss),
        "test_accuracy": float(test_acc),
        "epochs_trained": len(history.history["accuracy"])
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n✅  Project Flow (Training) Complete")
    print(f"    Best model saved at: {MODEL_DIR}/best_model.keras")
    print(f"    Test Accuracy: {test_acc*100:.2f}%")
