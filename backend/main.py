
from pathlib import Path
import io

import joblib
import numpy as np
import tensorflow as tf

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from backend.questionnaire_routes import router as questionnaire_router
from backend.feature_mapper import map_answers_to_features


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

DISEASE_MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"
STRESS_MODEL_PATH = MODEL_DIR / "stress_model.keras"
SCALER_PATH = MODEL_DIR / "stress_scaler.joblib"
LABEL_PATH = MODEL_DIR / "disease_labels.txt"


app = FastAPI(
    title="PlantGuard AI",
    description="Plant Disease and Stress Detection API",
    version="1.1",
)

app.include_router(questionnaire_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


disease_model = None
stress_model = None
stress_scaler = None
disease_labels = []


def normalize_fraction(value: float) -> float:
    """Convert percentage-style values such as 50 to 0.50."""
    value = float(value)
    if value > 1.0:
        value /= 100.0
    return value


def preprocess_image(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))
    image = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image, axis=0)


def predict_stress(features: dict):
    """Run stress prediction using the trained feature order."""
    feature_order = [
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
        "stress_intensity",
    ]

    values = [float(features[name]) for name in feature_order]
    X = np.asarray([values], dtype=np.float32)
    X_scaled = stress_scaler.transform(X)

    outputs = stress_model.predict(X_scaled, verbose=0)

    severity_probs = np.asarray(outputs[0]).reshape(-1)
    impact_probs = np.asarray(outputs[1]).reshape(-1)
    quality = float(np.asarray(outputs[2]).reshape(-1)[0])
    duration = float(np.asarray(outputs[3]).reshape(-1)[0])

    severity_labels = ["Mild", "Moderate", "Severe"]
    impact_labels = ["Beneficial", "Neutral", "Harmful"]

    return {
        "severity": severity_labels[int(np.argmax(severity_probs))],
        "severity_probabilities": {
            label: round(float(prob) * 100, 2)
            for label, prob in zip(severity_labels, severity_probs)
        },
        "impact": impact_labels[int(np.argmax(impact_probs))],
        "impact_probabilities": {
            label: round(float(prob) * 100, 2)
            for label, prob in zip(impact_labels, impact_probs)
        },
        "quality_score": round(float(np.clip(quality, 0, 100)), 2),
        "optimal_duration_hours": round(max(0.0, duration), 2),
    }


@app.on_event("startup")
def load_models():
    global disease_model, stress_model, stress_scaler, disease_labels

    required_files = [
        DISEASE_MODEL_PATH,
        STRESS_MODEL_PATH,
        SCALER_PATH,
        LABEL_PATH,
    ]

    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        raise RuntimeError("Missing model files:\n" + "\n".join(missing))

    print("Loading disease model...")
    disease_model = tf.keras.models.load_model(
        DISEASE_MODEL_PATH,
        compile=False,
    )

    print("Loading stress model...")
    stress_model = tf.keras.models.load_model(
        STRESS_MODEL_PATH,
        compile=False,
    )

    print("Loading stress scaler...")
    stress_scaler = joblib.load(SCALER_PATH)

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        disease_labels = [
            line.strip() for line in file if line.strip()
        ]

    model_classes = int(disease_model.output_shape[-1])

    if model_classes != len(disease_labels):
        raise RuntimeError(
            f"Disease model has {model_classes} outputs but "
            f"{len(disease_labels)} labels were found."
        )

    if int(stress_scaler.n_features_in_) != 11:
        raise RuntimeError(
            "The stress scaler must expect exactly 11 features."
        )

    print("Disease classes:", len(disease_labels))
    print("All models loaded successfully.")


@app.get("/")
def root():
    return {"message": "PlantGuard AI API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "disease_model": disease_model is not None,
        "stress_model": stress_model is not None,
        "stress_scaler": stress_scaler is not None,
        "disease_classes": len(disease_labels),
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    temperature: float = Form(...),
    humidity: float = Form(...),
    soil_moisture: float = Form(...),
    duration_hours: float = Form(...),
    antioxidant_level: float = Form(...),
    light_lux: float = Form(651.0),
    nutrient_index: float = Form(0.646),
    chlorophyll_index: float = Form(0.609),
    growth_rate_index: float = Form(0.976),
    yield_index: float = Form(0.930),
    stress_intensity: float = Form(0.383),
):
    if disease_model is None or stress_model is None or stress_scaler is None:
        raise HTTPException(
            status_code=500,
            detail="Models or scaler are not loaded.",
        )

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image.")

    image_bytes = await image.read()

    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    try:
        image_array = preprocess_image(image_bytes)

        # Image-based disease prediction remains enabled.
        disease_prediction = disease_model.predict(
            image_array,
            verbose=0,
        )

        disease_probabilities = disease_prediction[0]
        disease_index = int(np.argmax(disease_probabilities))
        disease_confidence = float(np.max(disease_probabilities))
        disease_name = disease_labels[disease_index]

        # Accept either fractions (0.50) or percentage-style values (50)
        # for indices that are normally represented on a 0–1 scale.
        soil_moisture = normalize_fraction(soil_moisture)
        antioxidant_level = normalize_fraction(antioxidant_level)
        nutrient_index = normalize_fraction(nutrient_index)
        chlorophyll_index = normalize_fraction(chlorophyll_index)
        growth_rate_index = normalize_fraction(growth_rate_index)
        stress_intensity = normalize_fraction(stress_intensity)

        # Yield index in the dataset can exceed 1, so only convert
        # clearly percentage-style values.
        if yield_index > 10:
            yield_index = yield_index / 100.0

        stress_features = {
            "temperature_c": temperature,
            "humidity_percent": humidity,
            "soil_moisture": soil_moisture,
            "stress_duration_hours": duration_hours,
            "light_lux": light_lux,
            "nutrient_index": nutrient_index,
            "antioxidant_level": antioxidant_level,
            "chlorophyll_index": chlorophyll_index,
            "growth_rate_index": growth_rate_index,
            "yield_index": yield_index,
            "stress_intensity": stress_intensity,
        }

        stress_result = predict_stress(stress_features)

        return {
            "disease": disease_name,
            "disease_confidence": round(disease_confidence * 100, 2),
            **stress_result,
            "inputs": stress_features,
            "warning": (
                "Stress estimates use a model trained on synthetic data "
                "and require validation against real plant observations."
            ),
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.post("/questionnaire-predict")
def questionnaire_predict(payload: dict):
    if stress_model is None or stress_scaler is None:
        raise HTTPException(
            status_code=500,
            detail="Stress model or scaler is not loaded.",
        )

    try:
        answers = payload.get("answers", {})
        features = map_answers_to_features(answers)

        # Use the same trained stress model as image-based prediction.
        stress_result = predict_stress(features)

        return {
            "status": "prediction_complete",
            "features": features,
            "predictions": stress_result,
            "warning": (
                "Questionnaire values are estimates, not sensor readings. "
                "The model was trained on synthetic data and needs "
                "validation with real plant observations."
            ),
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
