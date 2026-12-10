import numpy as np
import tensorflow as tf

IMAGE_SIZE = (224, 224)
FEATURES = ["temperature", "humidity", "soil_moisture", "duration_hours", "antioxidant_level"]
SEVERITY = ["Mild", "Moderate", "Severe"]
IMPACT = ["Beneficial", "Neutral", "Harmful"]


def build_model(num_disease_classes=38):
    image_input = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    tab_input = tf.keras.Input(shape=(len(FEATURES),), name="environment")

    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    base.trainable = False

    x1 = base(image_input, training=False)
    x1 = tf.keras.layers.GlobalAveragePooling2D()(x1)
    x1 = tf.keras.layers.Dropout(0.25)(x1)

    x2 = tf.keras.layers.Dense(32, activation="relu")(tab_input)
    x2 = tf.keras.layers.BatchNormalization()(x2)
    x2 = tf.keras.layers.Dropout(0.15)(x2)

    fusion = tf.keras.layers.Concatenate()([x1, x2])
    fusion = tf.keras.layers.Dense(256, activation="relu")(fusion)
    fusion = tf.keras.layers.BatchNormalization()(fusion)
    fusion = tf.keras.layers.Dropout(0.30)(fusion)

    outputs = {
        "disease": tf.keras.layers.Dense(num_disease_classes, activation="softmax", name="disease")(fusion),
        "stress_flag": tf.keras.layers.Dense(1, activation="sigmoid", name="stress_flag")(fusion),
        "severity": tf.keras.layers.Dense(3, activation="softmax", name="severity")(fusion),
        "impact": tf.keras.layers.Dense(3, activation="softmax", name="impact")(fusion),
        "quality": tf.keras.layers.Dense(1, activation="sigmoid", name="quality")(fusion),
        "optimal_duration": tf.keras.layers.Dense(1, activation="linear", name="optimal_duration")(fusion),
    }
    return tf.keras.Model([image_input, tab_input], outputs, name="PlantGuardMultiTask")


def preprocess_image(image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(image, dtype=np.float32)
    return np.expand_dims(arr, 0)
