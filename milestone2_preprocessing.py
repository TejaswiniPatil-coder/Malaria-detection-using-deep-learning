"""
Milestone 2: Data Pre-processing
==================================
Loads images, resizes, normalises, augments, splits, saves .npy files.
Run: python milestone2_preprocessing.py
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import json

DATASET_DIR   = "dataset"
PROCESSED_DIR = "processed"
CATEGORIES    = ["Parasitized", "Uninfected"]
IMG_SIZE      = (64, 64)

os.makedirs(PROCESSED_DIR, exist_ok=True)

def augment(img):
    if np.random.rand() > 0.5:
        img = img[:, ::-1, :]       # horizontal flip
    if np.random.rand() > 0.5:
        img = img[::-1, :, :]       # vertical flip
    delta = np.random.uniform(-0.15, 0.15)
    img = np.clip(img + delta, 0.0, 1.0)
    noise = np.random.normal(0, 0.02, img.shape)
    img = np.clip(img + noise, 0.0, 1.0)
    return img

print("=" * 60)
print("  MILESTONE 2: Data Pre-processing")
print("=" * 60)

# Load images
X, y = [], []
for label, cat in enumerate(CATEGORIES):
    cat_dir = os.path.join(DATASET_DIR, cat)
    files = [f for f in os.listdir(cat_dir)
             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"[INFO] Loading {cat}: {len(files)} images ...")
    for fname in files:
        try:
            img = Image.open(os.path.join(cat_dir, fname)).convert("RGB")
            img = img.resize(IMG_SIZE, Image.LANCZOS)
            arr = np.array(img, dtype=np.float32) / 255.0
            X.append(arr)
            y.append(label)
        except Exception as e:
            print(f"  [SKIP] {fname}: {e}")

X = np.array(X)
y = np.array(y)
print(f"[INFO] Loaded {len(X)} images | Shape: {X.shape}")
print(f"[INFO] Normalized pixel values to [0, 1]")

# Split
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

print(f"[INFO] Split → Train:{len(X_train)}  Val:{len(X_val)}  Test:{len(X_test)}")

# Augment training data
print("[INFO] Augmenting training data (x2) ...")
X_aug = np.array([augment(img) for img in X_train])
X_train = np.concatenate([X_train, X_aug])
y_train = np.concatenate([y_train, y_train])

# Shuffle
idx = np.random.permutation(len(X_train))
X_train, y_train = X_train[idx], y_train[idx]
print(f"[INFO] Augmented train size: {len(X_train)}")

# Save .npy files
print("[INFO] Saving processed data ...")
np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train)
np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
np.save(os.path.join(PROCESSED_DIR, "X_val.npy"),   X_val)
np.save(os.path.join(PROCESSED_DIR, "y_val.npy"),   y_val)
np.save(os.path.join(PROCESSED_DIR, "X_test.npy"),  X_test)
np.save(os.path.join(PROCESSED_DIR, "y_test.npy"),  y_test)

meta = {
    "img_size": list(IMG_SIZE),
    "categories": CATEGORIES,
    "train_size": int(len(X_train)),
    "val_size":   int(len(X_val)),
    "test_size":  int(len(X_test))
}
with open(os.path.join(PROCESSED_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"[DONE] Milestone 2 Complete - Files saved in '{PROCESSED_DIR}/'")
print(f"  X_train.npy, y_train.npy, X_val.npy, y_val.npy, X_test.npy, y_test.npy, meta.json")
