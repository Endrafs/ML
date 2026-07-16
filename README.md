# Machine_learning

## Library yang Digunakan

### Train Compare 3 Models

File: `train_compare_3_models_v2.py`

Library bawaan Python:
- `functools`
- `json`
- `sys`
- `time`
- `pathlib.Path`

Library eksternal:
- `numpy`
- `pandas`
- `matplotlib`
- `tensorflow`
- `tensorflow.keras`
- `tensorflow.keras.layers`
- `scikit-learn`

Modul `scikit-learn` yang digunakan:
- `train_test_split`
- `compute_class_weight`
- `accuracy_score`
- `precision_score`
- `recall_score`
- `f1_score`
- `classification_report`
- `confusion_matrix`

### Normalisasi Data

File: `normalize_dataset_all.py`

Library bawaan Python:
- `json`
- `sys`
- `shutil`
- `subprocess`
- `pathlib.Path`

Library eksternal:
- `Pillow` (`PIL.Image`)
- `tqdm`
- `numpy`
- `pandas`
- `matplotlib`
- `tensorflow`
- `scikit-learn`

Modul `scikit-learn` yang digunakan:
- `LabelEncoder`

Metode normalisasi:
- Custom CNN menggunakan normalisasi pixel dari `0-255` menjadi `0-1` dengan `image = image / 255.0`.
- EfficientNetB0 dan EfficientNetB1 menggunakan preprocessing bawaan TensorFlow: `tf.keras.applications.efficientnet.preprocess_input(image)`.
