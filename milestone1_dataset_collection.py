"""
Milestone 1: Dataset Collection
================================
Generates synthetic demo cell images (no Kaggle / internet needed).
Run: python milestone1_dataset_collection.py
"""

import os
import numpy as np
from PIL import Image

DATASET_DIR  = "dataset"
CATEGORIES   = ["Parasitized", "Uninfected"]
SAMPLE_COUNT = 150   # images per class

def generate_synthetic_data():
    print("[INFO] Generating synthetic demo dataset ...")
    np.random.seed(42)

    for cat in CATEGORIES:
        cat_dir = os.path.join(DATASET_DIR, cat)
        os.makedirs(cat_dir, exist_ok=True)

        for i in range(SAMPLE_COUNT):
            img_array = np.ones((64, 64, 3), dtype=np.uint8) * 240

            cx, cy, r = 32, 32, 20
            Y, X = np.ogrid[:64, :64]
            mask = (X - cx)**2 + (Y - cy)**2 <= r**2

            if cat == "Parasitized":
                img_array[mask] = [220, 130, 130]
                dot_mask = (X - 28)**2 + (Y - 28)**2 <= 4**2
                img_array[dot_mask] = [60, 20, 20]
            else:
                img_array[mask] = [200, 160, 160]

            noise = np.random.randint(-15, 15, img_array.shape, dtype=np.int16)
            img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            Image.fromarray(img_array).save(os.path.join(cat_dir, f"cell_{i:04d}.png"))

        print(f"  [OK] {cat}: {SAMPLE_COUNT} images saved -> {cat_dir}/")

def verify_dataset():
    print("\n[INFO] Dataset Verification:")
    total = 0
    for cat in CATEGORIES:
        cat_dir = os.path.join(DATASET_DIR, cat)
        if os.path.exists(cat_dir):
            files = [f for f in os.listdir(cat_dir)
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f"  {cat}: {len(files)} images")
            total += len(files)
    print(f"  TOTAL: {total} images")
    return total

if __name__ == "__main__":
    os.makedirs(DATASET_DIR, exist_ok=True)
    generate_synthetic_data()
    total = verify_dataset()
    print(f"\n[DONE] Milestone 1 Complete - {total} images ready in '{DATASET_DIR}/'")
