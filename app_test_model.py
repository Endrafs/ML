"""
Web app untuk testing 3 model klasifikasi PlantVillage.
Upload gambar daun, lihat prediksi dari Custom CNN, EfficientNetB0, EfficientNetB1.
"""

import base64
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import tensorflow as tf
except ModuleNotFoundError:
    print("\nERROR: TensorFlow belum terinstall. Jalankan: python -m pip install -r requirements.txt")
    sys.exit(1)

try:
    from flask import Flask, request, render_template, jsonify
except ModuleNotFoundError:
    print("\nERROR: Flask belum terinstall. Jalankan: python -m pip install flask")
    sys.exit(1)

try:
    import pandas as pd
except ModuleNotFoundError:
    print("\nERROR: pandas belum terinstall. Jalankan: python -m pip install pandas")
    sys.exit(1)

from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
LABEL_MAPPING_FILE = BASE_DIR / "outputs" / "normalization_all" / "label_mapping.csv"

IMAGE_SIZE_224 = (224, 224)
IMAGE_SIZE_240 = (240, 240)

MODEL_CONFIGS = [
    {"name": "Custom CNN",      "file": "custom_cnn_final.keras",      "image_size": IMAGE_SIZE_224, "preprocess": "div_255"},
    {"name": "EfficientNetB0",  "file": "efficientnetb0_final.keras",  "image_size": IMAGE_SIZE_224, "preprocess": "efficientnet"},
    {"name": "EfficientNetB1",  "file": "efficientnetb1_final.keras",  "image_size": IMAGE_SIZE_240, "preprocess": "efficientnet"},
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


def load_label_mapping():
    df = pd.read_csv(LABEL_MAPPING_FILE)
    if "label_name" not in df.columns:
        df = df.rename(columns={"label": "label_name"})
    return dict(zip(df["label_id"], df["label_name"]))


def load_models():
    models = {}
    for cfg in MODEL_CONFIGS:
        path = MODEL_DIR / cfg["file"]
        if not path.exists():
            print(f"  [SKIP] Model tidak ditemukan: {path}")
            continue
        print(f"  Memuat {cfg['name']}...")
        models[cfg["name"]] = {
            "model": keras.models.load_model(str(path)),
            "config": cfg,
        }
    return models


def preprocess_image(pil_image, target_size, method):
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    pil_image = pil_image.resize(target_size)
    img_array = np.array(pil_image, dtype=np.float32)

    if method == "div_255":
        img_array = img_array / 255.0
    elif method == "efficientnet":
        img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

    return np.expand_dims(img_array, axis=0)


def get_top_predictions(probabilities, label_map, top_k=3):
    top_indices = np.argsort(probabilities[0])[::-1][:top_k]
    results = []
    for idx in top_indices:
        label_name = label_map.get(int(idx), f"Unknown({idx})")
        confidence = float(probabilities[0][idx]) * 100
        results.append({
            "label": label_name,
            "confidence": round(confidence, 2),
            "label_id": int(idx),
        })
    return results


label_map = None
models = {}


@app.route("/", methods=["GET"])
def index():
    is_ready = len(models) > 0
    loaded = list(models.keys())
    return render_template("index.html", is_ready=is_ready, loaded_models=loaded)


@app.route("/predict", methods=["POST"])
def predict():
    if len(models) == 0:
        return jsonify({"error": "Tidak ada model yang dimuat."}), 400

    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file yang diupload."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Tidak ada file yang dipilih."}), 400

    try:
        image = Image.open(file)
    except Exception as e:
        return jsonify({"error": f"Gagal membaca gambar: {str(e)}"}), 400

    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    results = []
    for cfg in MODEL_CONFIGS:
        name = cfg["name"]
        if name not in models:
            results.append({
                "model_name": name,
                "error": "Model tidak dimuat",
                "predictions": [],
            })
            continue

        try:
            input_tensor = preprocess_image(image, cfg["image_size"], cfg["preprocess"])
            probs = models[name]["model"].predict(input_tensor, verbose=0)
            top_preds = get_top_predictions(probs, label_map, top_k=3)
            results.append({
                "model_name": name,
                "predictions": top_preds,
                "top_label": top_preds[0]["label"],
                "top_confidence": top_preds[0]["confidence"],
            })
        except Exception as e:
            results.append({
                "model_name": name,
                "error": str(e),
                "predictions": [],
            })

    best = max(
        [r for r in results if not r.get("error") and r.get("predictions")],
        key=lambda r: r["top_confidence"],
        default=None,
    )

    return jsonify({
        "image": img_b64,
        "results": results,
        "best_model": best["model_name"] if best else None,
        "best_prediction": best["top_label"] if best else None,
        "best_confidence": best["top_confidence"] if best else None,
    })


if __name__ == "__main__":
    print("=" * 60)
    print("PLANTVILLAGE MODEL TESTER")
    print("=" * 60)

    print("\nMemuat label mapping...")
    if not LABEL_MAPPING_FILE.exists():
        print(f"\nERROR: Label mapping tidak ditemukan: {LABEL_MAPPING_FILE}")
        print("Jalankan normalize_dataset_all.py terlebih dahulu.\n")
    else:
        label_map = load_label_mapping()
        print(f"  {len(label_map)} kelas ditemukan.")

    print("\nMemuat model-model...")
    models = load_models()

    if len(models) == 0:
        print("\nWARNING: Tidak ada model yang dimuat.")
        print("Jalankan train_compare_3_models_v2.py terlebih dahulu.")
        print("Halaman akan tetap bisa diakses tetapi tombol prediksi dinonaktifkan.\n")
    else:
        print(f"\n  {len(models)} model siap digunakan.")
        for name in models:
            print(f"    - {name}")

    print(f"\nMenjalankan server di http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
