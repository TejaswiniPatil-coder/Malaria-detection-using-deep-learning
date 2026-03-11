"""
MILESTONE 5: Application Building
====================================
Flask web app for real-time malaria cell image prediction.
Run: python milestone5_app.py
Open: http://127.0.0.1:5000
"""

import os, io, numpy as np
from flask import Flask, request, jsonify, render_template
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

MODEL_PATH  = "models/malaria_model.h5"
IMG_SIZE    = (64, 64)
CLASSES     = ["Parasitized", "Uninfected"]
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model once at startup
model = None
def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run `python milestone4_model.py` first.")
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"[INFO] Model loaded from {MODEL_PATH}")
    return model

def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    try:
        img = Image.open(io.BytesIO(file.read()))
        tensor = preprocess_image(img)
        mdl = get_model()
        prob = float(mdl.predict(tensor, verbose=0)[0][0])
        # prob close to 1 → Parasitized (index 0), close to 0 → Uninfected (index 1)
        label = CLASSES[0] if prob > 0.5 else CLASSES[1]
        confidence = prob if prob > 0.5 else 1 - prob
        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 4),
            "probability_parasitized": round(prob, 4),
            "probability_uninfected":  round(1 - prob, 4)
        })
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500

if __name__ == "__main__":
    print("="*60)
    print("  MILESTONE 5: Malaria Detection Web App")
    print("="*60)
    print("  URL: http://127.0.0.1:5000")
    print("  Make sure you ran milestone4_model.py first!")
    print("="*60)
    app.run(debug=True, host="0.0.0.0", port=5000)
