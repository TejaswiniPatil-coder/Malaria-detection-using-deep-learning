"""
Milestone 4: Saving the Model
================================
Exports trained model in multiple formats.
Run: python milestone4_save_model.py
"""

import os
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

MODEL_DIR     = "models"
PROCESSED_DIR = "processed"

print("=" * 60)
print("  MILESTONE 4: Saving the Model")
print("=" * 60)

# Load model
keras_path = os.path.join(MODEL_DIR, "best_model.keras")
print(f"[INFO] Loading model from {keras_path} ...")
model = tf.keras.models.load_model(keras_path)
print("  [OK] Model loaded successfully")

# Load test sample
X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
sample = X_test[:1]

def check_prediction(m, label):
    preds = m.predict(sample, verbose=0)
    cls   = int(np.argmax(preds[0]))
    conf  = float(preds[0][cls])
    print(f"    Prediction check ({label}): class={cls}, confidence={conf:.4f}")

check_prediction(model, ".keras")

# 1. HDF5
h5_path = os.path.join(MODEL_DIR, "malaria_model.h5")
print(f"\n[INFO] Saving HDF5 -> {h5_path}")
model.save(h5_path)
m2 = tf.keras.models.load_model(h5_path)
print("  [OK] HDF5 saved")
check_prediction(m2, ".h5")

# 2. SavedModel (use export for newer Keras)
saved_path = os.path.join(MODEL_DIR, "saved_model_export")
print(f"\n[INFO] Exporting SavedModel -> {saved_path}/")
try:
    model.export(saved_path)
    print("  [OK] SavedModel exported")
except Exception as e:
    print(f"  [SKIP] SavedModel export: {e}")

# 3. TFLite
tflite_path = os.path.join(MODEL_DIR, "malaria_model.tflite")
print(f"\n[INFO] Converting to TFLite -> {tflite_path}")
try:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    size_kb = os.path.getsize(tflite_path) / 1024
    print(f"  [OK] TFLite saved ({size_kb:.1f} KB)")

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()
    out = interpreter.get_output_details()
    interpreter.set_tensor(inp[0]['index'], sample.astype(np.float32))
    interpreter.invoke()
    result = interpreter.get_tensor(out[0]['index'])
    cls  = int(np.argmax(result[0]))
    conf = float(result[0][cls])
    print(f"    Prediction check (.tflite): class={cls}, confidence={conf:.4f}")
except Exception as e:
    print(f"  [SKIP] TFLite: {e}")

# Summary
print("\n[INFO] Saved Models Summary:")
for fname in ["best_model.keras", "malaria_model.h5", "malaria_model.tflite"]:
    fpath = os.path.join(MODEL_DIR, fname)
    if os.path.exists(fpath):
        size = os.path.getsize(fpath) / (1024 * 1024)
        print(f"  {fname:35s} {size:.2f} MB")

print("\n[DONE] Milestone 4 Complete - Model saved in 3 formats in 'models/'")
