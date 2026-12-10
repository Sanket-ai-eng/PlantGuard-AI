from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

import sys
sys.path.append(str(Path(__file__).parents[1]))
from backend.model import build_model, FEATURES

ROOT = Path(__file__).parents[1]
CSV = ROOT / "data" / "stress_labels.csv"
MODEL_OUT = ROOT / "models" / "plant_stress_multitask.keras"
SCALER_OUT = ROOT / "models" / "scaler.joblib"
LABEL_OUT = ROOT / "models" / "disease_labels.txt"

EPOCHS = 10
BATCH_SIZE = 16
NUM_DISEASE_CLASSES = 38


df = pd.read_csv(CSV)
required = FEATURES + [
    "image_path", "disease_class", "stress_flag", "severity",
    "impact", "quality_score", "optimal_duration_hours"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise SystemExit(f"Missing columns: {missing}")

# Keep only rows whose images exist.
df["image_path"] = df["image_path"].astype(str)
df = df[df["image_path"].map(lambda p: (ROOT / p).exists())].reset_index(drop=True)
if len(df) < 20:
    raise SystemExit("At least 20 valid image rows are required for a pipeline test.")

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["stress_flag"],
)

scaler = StandardScaler()
scaler.fit(train_df[FEATURES])
joblib.dump(scaler, SCALER_OUT)

classes = sorted(df["disease_class"].unique().astype(int).tolist())
if len(classes) > NUM_DISEASE_CLASSES:
    raise SystemExit("More than 38 disease classes found. Change NUM_DISEASE_CLASSES.")
LABEL_OUT.write_text("\n".join([f"Class {i}" for i in range(NUM_DISEASE_CLASSES)]), encoding="utf-8")


def make_ds(frame, shuffle=False):
    paths = np.array([str(ROOT / p) for p in frame.image_path])
    env = scaler.transform(frame[FEATURES]).astype("float32")
    labels = {
        "disease": frame.disease_class.values.astype("int32"),
        "stress_flag": frame.stress_flag.values.astype("float32"),
        "severity": frame.severity.values.astype("int32"),
        "impact": frame.impact.values.astype("int32"),
        "quality": frame.quality_score.values.astype("float32"),
        "optimal_duration": frame.optimal_duration_hours.values.astype("float32"),
    }
    ds = tf.data.Dataset.from_tensor_slices((paths, env, labels))

    def load(path, env_row, label_row):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (224, 224))
        img = tf.cast(img, tf.float32)
        return {"image": img, "environment": env_row}, label_row

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(512)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


model = build_model(NUM_DISEASE_CLASSES)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss={
        "disease": "sparse_categorical_crossentropy",
        "stress_flag": "binary_crossentropy",
        "severity": "sparse_categorical_crossentropy",
        "impact": "sparse_categorical_crossentropy",
        "quality": "mse",
        "optimal_duration": "mse",
    },
    loss_weights={
        "disease": 0.5,
        "stress_flag": 1.5,
        "severity": 1.0,
        "impact": 1.0,
        "quality": 1.0,
        "optimal_duration": 0.5,
    },
    metrics={
        "disease": ["accuracy"],
        "stress_flag": ["accuracy"],
        "severity": ["accuracy"],
        "impact": ["accuracy"],
        "quality": ["mae"],
        "optimal_duration": ["mae"],
    },
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(MODEL_OUT, monitor="val_loss", save_best_only=True),
]

model.fit(
    make_ds(train_df, True),
    validation_data=make_ds(val_df),
    epochs=EPOCHS,
    callbacks=callbacks,
)

model.save(MODEL_OUT)
print(f"Saved model: {MODEL_OUT}")
print(f"Saved scaler: {SCALER_OUT}")
