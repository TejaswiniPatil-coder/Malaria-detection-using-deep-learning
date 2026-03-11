"""
MASTER RUNNER — Executes all milestones in order
=================================================
Run: python run_all.py
"""

print("\n" + "="*60)
print("  MALARIA DETECTION USING DEEP LEARNING")
print("  Full Project Pipeline")
print("="*60 + "\n")

# Milestone 1 — Dataset Collection
from milestone1_dataset_collection import collect_dataset
collect_dataset()

# Milestone 2 — Pre-processing (included in milestone 4 call)
print("="*60)
print("  MILESTONE 2: Data Pre-processing — will run inside training")
print("="*60 + "\n")

# Milestone 3 — Initial visualization (samples + distribution)
from milestone3_visualization import visualize_all
visualize_all()  # sample images + distribution only

# Milestone 4 — Model Training + Saving (calls preprocessing + full visualization)
from milestone4_model import train
train()

print("\n" + "="*60)
print("  CONCLUSION")
print("="*60)
print("""
  Project Summary:
  ----------------
  * Milestone 1: Collected/generated malaria cell image dataset
                 (Parasitized + Uninfected classes)
  
  * Milestone 2: Preprocessed images — normalized, augmented,
                 split into train/val/test sets
  
  * Milestone 3: Visualized samples, class distribution,
                 training curves, and confusion matrix
  
  * Milestone 4: Built CNN model (3 conv blocks + dense head),
                 trained with early stopping, saved to models/
  
  * Milestone 5: Flask web application ready to run!
                 → python milestone5_app.py
                 → Open http://127.0.0.1:5000

  All visualizations saved to: ./visualizations/
  Trained model saved to:      ./models/malaria_model.h5

  Deep Learning Tech Stack:
  ┌─────────────────────────────────────────────┐
  │  TensorFlow / Keras   — Model building      │
  │  OpenCV / Pillow      — Image processing    │
  │  scikit-learn         — Metrics & splits    │
  │  Matplotlib / Seaborn — Visualization       │
  │  Flask                — Web application     │
  └─────────────────────────────────────────────┘
""")
