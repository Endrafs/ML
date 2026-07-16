import functools
import json
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as error:
    print(f"\nERROR: Dependency belum terinstall: {error.name}")
    print("Jalankan: python -m pip install -r requirements.txt\n")
    sys.exit(1)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ModuleNotFoundError:
    print("\nERROR: Install TensorFlow terlebih dahulu.")
    if sys.version_info >= (3, 14):
        print("TensorFlow belum tersedia untuk Python 3.14 atau lebih tinggi di lingkungan ini.")
        print("Gunakan Python 3.11 atau 3.12, atau buat environment baru yang mendukung TensorFlow.")
    print("Jalankan: python -m pip install -r requirements.txt\n")
    sys.exit(1)

try:
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        classification_report,
        confusion_matrix,
    )
except ModuleNotFoundError as error:
    print(f"\nERROR: Dependency belum terinstall: {error.name}")
    print("Jalankan: python -m pip install -r requirements.txt\n")
    sys.exit(1)


# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent
METADATA_FILE = BASE_DIR / "outputs" / "normalization_all" / "normalized_dataset_metadata.csv"
LABEL_MAPPING_FILE = BASE_DIR / "outputs" / "normalization_all" / "label_mapping.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "three_models_comparison_v2"
MODEL_DIR = BASE_DIR / "models"

IMAGE_SIZE = (224, 224)
EFFICIENTNETB1_IMAGE_SIZE = (240, 240)  # resolusi resmi rekomendasi untuk EfficientNetB1
BATCH_SIZE = 39
EPOCHS = 15                      

LEARNING_RATE = 0.001
RANDOM_STATE = 42
MAX_SAMPLES_PER_CLASS_FOR_SPLIT = 150  

SOURCE_FILTER = "grayscale" #grayscale, segmented 

USE_AUGMENTATION = True

FINE_TUNE = True
FINE_TUNE_EPOCHS = 15                     # TODO: isi jumlah epoch fase 2 (fine-tuning) yang final.
                                           # Sama seperti EPOCHS di atas, cek lagi patience callback-nya.
FINE_TUNE_LEARNING_RATE = 1e-5
FINE_TUNE_UNFREEZE_LAYERS = 30  # jumlah layer teratas base model yang dibuka


# ============================================================================
# DATASET HANDLING
# ============================================================================

def load_metadata():
    """Load metadata dan label mapping hasil normalize_dataset_all.py."""
    print("\nloading metadata...")

    if not METADATA_FILE.exists() or not LABEL_MAPPING_FILE.exists():
        print("\nERROR: File metadata normalisasi tidak ditemukan.")
        print("Jalankan normalize_dataset_all.py terlebih dahulu.\n")
        sys.exit(1)

    df = pd.read_csv(METADATA_FILE)
    label_mapping = pd.read_csv(LABEL_MAPPING_FILE)

    required_columns = {"image_path", "label", "label_id", "source", "filename"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        print(f"\nERROR: Kolom metadata kurang: {sorted(missing_columns)}")
        sys.exit(1)

    if df.empty:
        print("\nERROR: Total gambar 0.")
        sys.exit(1)

    return df, label_mapping


def filter_dataset(df):
    """Filter source, lalu ambil PALING BANYAK MAX_SAMPLES_PER_CLASS_FOR_SPLIT gambar per kelas.

    Ini jumlah pasti, bukan persentase/tebakan:
    - Kelas dengan data > cap -> diambil PERSIS sejumlah cap (random_state tetap, jadi subset
      yang terpilih selalu sama setiap kali script dijalankan ulang).
    - Kelas dengan data <= cap -> semua datanya dipakai apa adanya, TIDAK dipaksa/di-reka sampai
      jumlah cap.
    """
    print("\nfiltering dataset...")

    df = df.copy()
    if SOURCE_FILTER == "all":
        print("WARNING: Menggunakan color + grayscale + segmented bisa menyebabkan data leakage jika gambar yang sama muncul dalam versi berbeda.")
    elif SOURCE_FILTER in {"color", "grayscale", "segmented"}:
        df = df[df["source"] == SOURCE_FILTER].copy()
    else:
        print(f"\nERROR: SOURCE_FILTER tidak valid: {SOURCE_FILTER}")
        print('Gunakan "color", "grayscale", "segmented", atau "all".')
        sys.exit(1)

    if df.empty:
        print("\nERROR: Total gambar 0 setelah filter.")
        sys.exit(1)

    sampled_indices = []
    classes_below_cap = []
    for label_id, group in df.groupby("label_id"):
        if len(group) <= MAX_SAMPLES_PER_CLASS_FOR_SPLIT:
            sampled_indices.extend(group.index.tolist())
            if len(group) < MAX_SAMPLES_PER_CLASS_FOR_SPLIT:
                classes_below_cap.append((label_id, len(group)))
        else:
            sampled_indices.extend(
                group.sample(n=MAX_SAMPLES_PER_CLASS_FOR_SPLIT, random_state=RANDOM_STATE).index.tolist()
            )

    df = df.loc[sampled_indices].sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    if classes_below_cap:
        print(f"INFO: {len(classes_below_cap)} kelas datanya di bawah cap ({MAX_SAMPLES_PER_CLASS_FOR_SPLIT}), semua data kelas tsb tetap dipakai apa adanya:")
        for label_id, count in classes_below_cap[:10]:
            print(f"  label_id={label_id}: {count} gambar (cap={MAX_SAMPLES_PER_CLASS_FOR_SPLIT})")

    print(f"Total data setelah filter: {len(df)}")
    print(f"Jumlah kelas: {df['label_id'].nunique()}")
    print("Jumlah data per source:")
    print(df["source"].value_counts().sort_index())

    return df.reset_index(drop=True)


def split_dataset(df):
    """Split dataset menjadi train 80%, validation 10%, test 10%.
    Kelas dengan sampel < 3 akan di-skip (tidak bisa stratified split)."""
    print("\nsplitting dataset...")

    # Filter kelas yang punya minimal 3 sampel agar stratified split tidak gagal
    class_counts = df["label_id"].value_counts()
    valid_classes = class_counts[class_counts >= 3].index
    skipped_classes = class_counts[class_counts < 3]

    if len(skipped_classes) > 0:
        print(f"WARNING: {len(skipped_classes)} kelas di-skip karena sampel < 3:")
        for cid, cnt in skipped_classes.items():
            print(f"  label_id={cid}: {cnt} sampel")
        df = df[df["label_id"].isin(valid_classes)].copy()
        print(f"Data tersisa setelah skip kelas langka: {len(df)}")

    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )

    # Untuk split kedua, pastikan lagi tidak ada kelas dengan 1 sampel di temp_df
    temp_counts = temp_df["label_id"].value_counts()
    temp_single = temp_counts[temp_counts < 2].index
    if len(temp_single) > 0:
        print(f"WARNING: {len(temp_single)} kelas di temp_df hanya punya 1 sampel, split non-stratified...")
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=RANDOM_STATE,
            stratify=None,  # fallback: tidak pakai stratify
        )
    else:
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.5,
            random_state=RANDOM_STATE,
            stratify=temp_df["label_id"],
        )

    print(f"Jumlah data train: {len(train_df)}")
    print(f"Jumlah data validation: {len(val_df)}")
    print(f"Jumlah data test: {len(test_df)}")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def create_label_info(label_mapping, df):
    """Buat mapping label_id ke nama label sesuai data yang dipakai."""
    label_mapping = label_mapping.copy()
    if "label_name" not in label_mapping.columns:
        label_mapping = label_mapping.rename(columns={"label": "label_name"})

    id_to_label = dict(zip(label_mapping["label_id"], label_mapping["label_name"]))
    used_label_ids = sorted(df["label_id"].unique())
    class_names = [id_to_label[label_id] for label_id in used_label_ids]

    return id_to_label, class_names


# ============================================================================
# PREPROCESSING PIPELINES
# ============================================================================

def load_image_for_cnn(image_path, label_id, image_size):
    """Load gambar dan normalisasi 0-1 untuk Custom CNN."""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32)

    # Normalisasi untuk Custom CNN: pixel 0-255 menjadi 0-1
    image = image / 255.0

    return image, label_id


def load_image_for_efficientnet(image_path, label_id, image_size):
    """Load gambar dan gunakan preprocessing bawaan EfficientNet."""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32)

    # Preprocessing bawaan EfficientNet
    image = tf.keras.applications.efficientnet.preprocess_input(image)

    return image, label_id


def create_tf_dataset(df, model_type, image_size, shuffle=False):
    """Buat tf.data pipeline sesuai tipe model dan ukuran gambar model tersebut."""
    print(f"creating dataset pipeline for {model_type} ({image_size[0]}x{image_size[1]})...")

    image_paths = df["image_path"].astype(str).values
    labels = df["label_id"].values

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    if model_type == "cnn":
        loader = functools.partial(load_image_for_cnn, image_size=image_size)
    elif model_type == "efficientnet":
        loader = functools.partial(load_image_for_efficientnet, image_size=image_size)
    else:
        raise ValueError(f"model_type tidak valid: {model_type}")

    dataset = dataset.map(loader, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        dataset = dataset.shuffle(buffer_size=1000, seed=RANDOM_STATE)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def compute_class_weights(train_df):
    """Hitung class weight untuk dataset imbalanced."""
    classes = np.sort(train_df["label_id"].unique())
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label_id"].values,
    )
    return {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}


# ============================================================================
# MODELS
# ============================================================================

def build_augmentation_block():
    """Layer augmentasi. Otomatis hanya aktif saat training (training=True),
    tidak berpengaruh saat model.evaluate()/model.predict()."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )


def build_custom_cnn(num_classes, image_size=IMAGE_SIZE):
    """Build model Custom CNN. Return (model, base_model=None)."""
    inputs = keras.Input(shape=image_size + (3,))
    x = build_augmentation_block()(inputs) if USE_AUGMENTATION else inputs

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="custom_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, None


def _build_efficientnet(num_classes, image_size, efficientnet_cls, model_name):
    """Helper generik untuk EfficientNetB0/B1. Return (model, base_model)."""
    inputs = keras.Input(shape=image_size + (3,))
    x = build_augmentation_block()(inputs) if USE_AUGMENTATION else inputs

    base_model = efficientnet_cls(
        input_shape=image_size + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name=model_name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def build_efficientnetb0(num_classes, image_size=IMAGE_SIZE):
    """Build EfficientNetB0 transfer learning. Return (model, base_model)."""
    return _build_efficientnet(num_classes, image_size, tf.keras.applications.EfficientNetB0, "efficientnetb0")


def build_efficientnetb1(num_classes, image_size=EFFICIENTNETB1_IMAGE_SIZE):
    """Build EfficientNetB1 transfer learning. Return (model, base_model)."""
    return _build_efficientnet(num_classes, image_size, tf.keras.applications.EfficientNetB1, "efficientnetb1")


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

class CombinedHistory:
    """Wrapper sederhana supaya history hasil fase 1 + fase 2 (fine-tuning)
    tetap punya interface `.history` seperti objek History bawaan Keras."""

    def __init__(self, history_dict):
        self.history = history_dict


def _build_callbacks(model_name):
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=30,               # <-- dari 3 → 30, agar training bisa sampai ~120 epoch
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_DIR / f"{model_name}_best.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=10,               # <-- dari 2 → 10, lebih sabar sebelum menurunkan LR
            min_lr=1e-6,
        ),
    ]


def train_single_model(model, base_model, model_name, model_type, train_ds, val_ds, class_weight):
    """Train satu model (dengan opsi fine-tuning untuk EfficientNet) dan
    simpan history serta model final."""
    print(f"\ntraining {model_name}...")

    model_output_dir = OUTPUT_DIR / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    # Fase 1: feature extraction (base model dibekukan, sama seperti v1)
    history_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=_build_callbacks(model_name),
        verbose=1,
    )
    combined_history = dict(history_phase1.history)

    # Fase 2: fine-tuning (hanya untuk EfficientNet, dan hanya jika FINE_TUNE aktif)
    if FINE_TUNE and base_model is not None:
        print(f"fine-tuning {model_name}: membuka {FINE_TUNE_UNFREEZE_LAYERS} layer teratas base model...")

        base_model.trainable = True
        for layer in base_model.layers[:-FINE_TUNE_UNFREEZE_LAYERS]:
            layer.trainable = False

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        history_phase2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=FINE_TUNE_EPOCHS,
            class_weight=class_weight,
            callbacks=_build_callbacks(model_name),
            verbose=1,
        )
        for key, values in history_phase2.history.items():
            combined_history.setdefault(key, [])
            combined_history[key] = combined_history[key] + values

    training_time_minutes = (time.time() - start_time) / 60.0
    history = CombinedHistory(combined_history)

    history_df = pd.DataFrame(combined_history)
    history_df.to_csv(model_output_dir / "training_history.csv", index=False)

    model.save(MODEL_DIR / f"{model_name}_final.keras")

    return history, training_time_minutes


def evaluate_single_model(model, model_name, test_ds, test_df, id_to_label, training_time_minutes):
    """Evaluasi satu model pada test set dan simpan hasilnya."""
    print(f"evaluating {model_name}...")

    model_output_dir = OUTPUT_DIR / model_name
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)

    probabilities = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = test_df["label_id"].values

    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    report_dict = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(model_output_dir / "classification_report.csv")

    final_model_file = MODEL_DIR / f"{model_name}_final.keras"
    model_file_size_mb = final_model_file.stat().st_size / (1024 * 1024)

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "training_time_minutes": float(training_time_minutes),
        "model_parameters": int(model.count_params()),
        "model_file_size_mb": float(model_file_size_mb),
    }
    with open(model_output_dir / "evaluation_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    sample_predictions = test_df[["image_path", "label", "label_id", "source", "filename"]].copy()
    sample_predictions["predicted_label_id"] = y_pred
    sample_predictions["predicted_label"] = [id_to_label.get(int(label_id), str(label_id)) for label_id in y_pred]
    sample_predictions["confidence"] = np.max(probabilities, axis=1)
    sample_predictions.to_csv(model_output_dir / "sample_predictions.csv", index=False)

    return metrics, y_true, y_pred


def save_training_plot(history, model_name):
    """Simpan plot accuracy dan loss training."""
    model_output_dir = OUTPUT_DIR / model_name
    history_data = history.history

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history_data.get("accuracy", []), label="train_accuracy")
    axes[0].plot(history_data.get("val_accuracy", []), label="val_accuracy")
    axes[0].set_title(f"{model_name} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history_data.get("loss", []), label="train_loss")
    axes[1].plot(history_data.get("val_loss", []), label="val_loss")
    axes[1].set_title(f"{model_name} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(model_output_dir / "training_plot.png", dpi=200)
    plt.close()


def save_confusion_matrix(y_true, y_pred, model_name, class_names):
    """Simpan confusion matrix sebagai gambar matplotlib."""
    model_output_dir = OUTPUT_DIR / model_name
    matrix = confusion_matrix(y_true, y_pred)

    fig_size = max(10, len(class_names) * 0.35)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(f"{model_name} Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    plt.savefig(model_output_dir / "confusion_matrix.png", dpi=200)
    plt.close()


def save_model_explanation():
    """Simpan file penjelasan model dan hyperparameter untuk presentasi."""
    print("saving presentation explanation...")

    explanation = f"""# Model Explanation (v2)

## 1. Buat Model Baru

Project ini membuat 3 model image classification: Custom CNN, EfficientNetB0, dan EfficientNetB1.
Ketiganya termasuk supervised learning, multiclass image classification, dan CNN-based model.
Dataset yang digunakan adalah PlantVillage dengan 38 kelas penyakit/tanaman.

Perubahan dari v1: ditambahkan data augmentation dan fine-tuning bertahap untuk EfficientNet,
serta EfficientNetB1 memakai resolusi input 240x240 (bukan 224x224) sesuai rekomendasi resminya.

## 2. Hyperparameter

| Hyperparameter | Nilai |
|---|---|
| Image size (Custom CNN, EfficientNetB0) | {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} |
| Image size (EfficientNetB1) | {EFFICIENTNETB1_IMAGE_SIZE[0]} x {EFFICIENTNETB1_IMAGE_SIZE[1]} |
| Batch size | {BATCH_SIZE} |
| Epochs (feature extraction) | {EPOCHS} |
| Epochs (fine-tuning EfficientNet) | {FINE_TUNE_EPOCHS if FINE_TUNE else 0} |
| Optimizer | Adam |
| Learning rate (feature extraction) | {LEARNING_RATE} |
| Learning rate (fine-tuning) | {FINE_TUNE_LEARNING_RATE if FINE_TUNE else "-"} |
| Layer dibuka saat fine-tuning | {FINE_TUNE_UNFREEZE_LAYERS if FINE_TUNE else 0} layer teratas |
| Loss function | sparse_categorical_crossentropy |
| Activation output | softmax |
| Dropout | Custom CNN 0.5, EfficientNet 0.3 |
| Data augmentation | {"RandomFlip, RandomRotation, RandomZoom, RandomContrast" if USE_AUGMENTATION else "Tidak ada"} |
| Class weight | Ya, balanced berdasarkan data train |
| Max samples per kelas | {MAX_SAMPLES_PER_CLASS_FOR_SPLIT} |
| Train/val/test split | 80% / 10% / 10% |

## 3. Cara Kerja / Algoritma Model

Custom CNN menerima gambar (setelah augmentasi saat training), convolution mengambil fitur visual,
pooling mengecilkan dimensi, dense layer melakukan klasifikasi, dan softmax menghasilkan probabilitas kelas.

EfficientNetB0 dan EfficientNetB1 dilatih dua fase:
1. Feature extraction - base model ImageNet dibekukan, hanya classifier head baru yang dilatih.
2. Fine-tuning - beberapa layer teratas base model dibuka dan dilatih ulang dengan learning rate
   jauh lebih kecil, supaya fitur pretrained sedikit menyesuaikan ke domain PlantVillage.

Perbedaan utama: Custom CNN belajar fitur dari awal, sedangkan EfficientNet memakai transfer learning
dari ImageNet plus fine-tuning bertahap. Perbandingan 3 model membantu melihat trade-off antara akurasi,
waktu training, dan ukuran model.

## 4. Kesimpulan Sementara

- Model terbaik berdasarkan test accuracy: isi setelah training selesai.
- Model terbaik berdasarkan macro F1-score: isi setelah training selesai.
- Model tercepat berdasarkan training time: isi setelah training selesai.
- Model paling ringan berdasarkan model size: isi setelah training selesai.
"""

    hyperparameters = f"""# Hyperparameters (v2)

- Image size: ukuran gambar input; {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} untuk Custom CNN & EfficientNetB0,
  {EFFICIENTNETB1_IMAGE_SIZE[0]}x{EFFICIENTNETB1_IMAGE_SIZE[1]} untuk EfficientNetB1.
- Batch size: jumlah gambar yang diproses model dalam satu langkah training.
- Epoch: satu putaran penuh model melihat seluruh data train.
- Learning rate: besar langkah optimizer saat memperbarui bobot model (lebih kecil saat fine-tuning
  agar bobot pretrained tidak rusak).
- Optimizer: algoritma untuk memperbaiki bobot model; script ini memakai Adam.
- Data augmentation: transformasi acak (flip, rotasi, zoom, kontras) pada gambar training agar model
  lebih tahan terhadap variasi dan tidak mudah overfitting pada data yang jumlahnya terbatas.
- Fine-tuning: tahap lanjutan setelah feature extraction, membuka sebagian layer base model pretrained
  agar bisa ikut belajar dari data PlantVillage.
- Dropout: teknik mematikan sebagian neuron saat training agar model tidak mudah overfitting.
- Loss function: fungsi yang mengukur kesalahan prediksi; script ini memakai sparse_categorical_crossentropy.
- Activation softmax: mengubah output akhir menjadi probabilitas untuk setiap kelas.
- Class weight: bobot tambahan untuk kelas yang datanya lebih sedikit agar training lebih seimbang.
- Max samples per kelas: jumlah PASTI gambar maksimal per kelas yang dipakai (bukan persentase);
  kelas dengan data lebih sedikit dari angka ini tetap memakai semua datanya apa adanya.
- Train/validation/test split: pembagian data untuk belajar, validasi saat training, dan evaluasi akhir.
"""

    with open(OUTPUT_DIR / "MODEL_EXPLANATION.md", "w", encoding="utf-8") as file:
        file.write(explanation)

    with open(OUTPUT_DIR / "HYPERPARAMETERS.md", "w", encoding="utf-8") as file:
        file.write(hyperparameters)


# ============================================================================
# COMPARISON
# ============================================================================

def compare_all_models(results):
    """Simpan tabel dan diagram perbandingan semua model."""
    print("\ncreating comparison report...")

    comparison_df = pd.DataFrame(results)
    comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    plot_specs = [
        ("test_accuracy", "Test Accuracy", "comparison_accuracy.png"),
        ("f1_macro", "Macro F1-score", "comparison_f1_score.png"),
        ("training_time_minutes", "Training Time (minutes)", "comparison_training_time.png"),
        ("model_file_size_mb", "Model Size (MB)", "comparison_model_size.png"),
    ]

    for column, title, filename in plot_specs:
        plt.figure(figsize=(8, 5))
        plt.bar(comparison_df["model_name"], comparison_df[column], color=["#2f80ed", "#27ae60", "#f2994a"])
        plt.title(title)
        plt.xlabel("Model")
        plt.ylabel(title)
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / filename, dpi=200)
        plt.close()

    return comparison_df


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Jalankan training dan comparison 3 model."""
    print("=" * 75)
    print("TRAIN 3 MODELS COMPARISON V2 - CUSTOM CNN, EFFICIENTNETB0, EFFICIENTNETB1")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df, label_mapping = load_metadata()
    df = filter_dataset(df)
    train_df, val_df, test_df = split_dataset(df)
    id_to_label, class_names = create_label_info(label_mapping, train_df)  # <-- dari train_df, bukan df
    num_classes = len(class_names)
    class_weight = compute_class_weights(train_df)

    model_configs = [
        {
            "model_name": "custom_cnn",
            "display_name": "Custom CNN",
            "model_type": "cnn",
            "builder": build_custom_cnn,
            "image_size": IMAGE_SIZE,
            "preprocessing_method": "image / 255.0 + augmentation",
            "notes": "Custom CNN trained from scratch, dengan augmentasi",
        },
        {
            "model_name": "efficientnetb0",
            "display_name": "EfficientNetB0",
            "model_type": "efficientnet",
            "builder": build_efficientnetb0,
            "image_size": IMAGE_SIZE,
            "preprocessing_method": "efficientnet.preprocess_input + augmentation",
            "notes": "EfficientNetB0 transfer learning + fine-tuning bertahap",
        },
        {
            "model_name": "efficientnetb1",
            "display_name": "EfficientNetB1",
            "model_type": "efficientnet",
            "builder": build_efficientnetb1,
            "image_size": EFFICIENTNETB1_IMAGE_SIZE,
            "preprocessing_method": "efficientnet.preprocess_input + augmentation",
            "notes": "EfficientNetB1 transfer learning + fine-tuning bertahap, resolusi 240x240",
        },
    ]

    comparison_results = []

    for config in model_configs:
        model_name = config["model_name"]
        display_name = config["display_name"]
        image_size = config["image_size"]

        try:
            print(f"\ntraining {display_name}")
            train_ds = create_tf_dataset(train_df, config["model_type"], image_size, shuffle=True)
            val_ds = create_tf_dataset(val_df, config["model_type"], image_size, shuffle=False)
            test_ds = create_tf_dataset(test_df, config["model_type"], image_size, shuffle=False)

            model, base_model = config["builder"](num_classes, image_size=image_size)
            history, training_time = train_single_model(
                model,
                base_model,
                model_name,
                config["model_type"],
                train_ds,
                val_ds,
                class_weight,
            )
            save_training_plot(history, model_name)

            print(f"evaluating {display_name}")
            metrics, y_true, y_pred = evaluate_single_model(
                model,
                model_name,
                test_ds,
                test_df,
                id_to_label,
                training_time,
            )
            save_confusion_matrix(y_true, y_pred, model_name, class_names)

            comparison_results.append({
                "model_name": display_name,
                "model_type": config["model_type"],
                "test_accuracy": metrics["test_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "training_time_minutes": metrics["training_time_minutes"],
                "model_parameters": metrics["model_parameters"],
                "model_file_size_mb": metrics["model_file_size_mb"],
                "preprocessing_method": config["preprocessing_method"],
                "notes": config["notes"],
            })

        except Exception as error:
            print(f"\nERROR: Training model {display_name} gagal.")
            print(f"Detail error: {error}")
            raise

    comparison_df = compare_all_models(comparison_results)
    save_model_explanation()

    print("\ncompleted")
    print("=" * 75)
    print("RINGKASAN PERBANDINGAN MODEL")
    print("=" * 75)
    print(comparison_df[[
        "model_name",
        "test_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "training_time_minutes",
        "model_file_size_mb",
    ]])
    print(f"\nOutput folder: {OUTPUT_DIR}")
    print(f"Model folder: {MODEL_DIR}")


if __name__ == "__main__":
    main()