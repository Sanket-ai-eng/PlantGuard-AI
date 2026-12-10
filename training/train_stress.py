from pathlib import Path
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "plant_stress_synthetic_dataset.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

EPOCHS = 30
BATCH_SIZE = 32
SEED = 42

print("Loading dataset...")
print(DATA_FILE)

df = pd.read_csv(DATA_FILE)

print("\nDataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

features = [
    "temperature_c",
    "humidity_percent",
    "soil_moisture",
    "stress_duration_hours",
    "light_lux",
    "nutrient_index",
    "antioxidant_level",
    "chlorophyll_index",
    "growth_rate_index",
    "yield_index",
    "stress_intensity"
]

target_severity = "severity"
target_impact = "impact"
target_quality = "quality_score"
target_duration = "optimal_stress_duration_hours"

severity_map = {
    "Mild": 0,
    "Moderate": 1,
    "Severe": 2
}

impact_map = {
    "Beneficial": 0,
    "Neutral": 1,
    "Harmful": 2
}

X = df[features].copy()

y_severity = df[target_severity].map(severity_map)
y_impact = df[target_impact].map(impact_map)
y_quality = df[target_quality].values
y_duration = df[target_duration].values

X_train, X_val, y_severity_train, y_severity_val, y_impact_train, y_impact_val, y_quality_train, y_quality_val, y_duration_train, y_duration_val = train_test_split(
    X,
    y_severity,
    y_impact,
    y_quality,
    y_duration,
    test_size=0.2,
    random_state=SEED
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

joblib.dump(
    scaler,
    MODEL_DIR / "stress_scaler.joblib"
)

print("\nScaler saved.")

inputs = tf.keras.Input(shape=(len(features),))

x = tf.keras.layers.Dense(128, activation="relu")(inputs)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Dropout(0.3)(x)

x = tf.keras.layers.Dense(64, activation="relu")(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Dropout(0.2)(x)

x = tf.keras.layers.Dense(32, activation="relu")(x)

severity_output = tf.keras.layers.Dense(
    3,
    activation="softmax",
    name="severity"
)(x)

impact_output = tf.keras.layers.Dense(
    3,
    activation="softmax",
    name="impact"
)(x)

quality_output = tf.keras.layers.Dense(
    1,
    activation="linear",
    name="quality"
)(x)

duration_output = tf.keras.layers.Dense(
    1,
    activation="linear",
    name="duration"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=[
        severity_output,
        impact_output,
        quality_output,
        duration_output
    ]
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss={
        "severity": "sparse_categorical_crossentropy",
        "impact": "sparse_categorical_crossentropy",
        "quality": "mse",
        "duration": "mse"
    },
    metrics={
        "severity": "accuracy",
        "impact": "accuracy",
        "quality": "mae",
        "duration": "mae"
    }
)

model.summary()

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    MODEL_DIR / "stress_model_best.keras",
    monitor="val_loss",
    save_best_only=True
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    {
        "severity": y_severity_train,
        "impact": y_impact_train,
        "quality": y_quality_train,
        "duration": y_duration_train
    },
    validation_data=(
        X_val,
        {
            "severity": y_severity_val,
            "impact": y_impact_val,
            "quality": y_quality_val,
            "duration": y_duration_val
        }
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint, early_stop]
)

model.save(
    MODEL_DIR / "stress_model.keras"
)

print("\nTraining completed.")

print(
    "Model saved:",
    MODEL_DIR / "stress_model.keras"
)

print(
    "Best model saved:",
    MODEL_DIR / "stress_model_best.keras"
)

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["severity_accuracy"],
    label="Severity Accuracy"
)

plt.plot(
    history.history["val_severity_accuracy"],
    label="Validation Severity Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Stress Severity Accuracy")
plt.legend()

plt.savefig(
    MODEL_DIR / "stress_severity_accuracy.png"
)

plt.close()

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Stress Model Loss")
plt.legend()

plt.savefig(
    MODEL_DIR / "stress_loss.png"
)

plt.close()

print("Training graphs saved.")