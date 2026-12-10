
from typing import Any, Dict


LEAF_COLOR = {
    "healthy green": 1.00,
    "light green": 0.78,
    "pale green": 0.62,
    "yellow patches": 0.42,
    "mostly yellow": 0.22,
    "brown/dry": 0.10,
}

LEAF_COVERAGE = {
    "all leaves look similar": 1.00,
    "a few leaves affected (less than 25%)": 0.85,
    "about half the leaves affected": 0.60,
    "most leaves affected (more than 75%)": 0.30,
}

SOIL = {
    "very dry, dusty": 0.10,
    "dry": 0.25,
    "slightly moist": 0.45,
    "moist": 0.70,
    "wet / waterlogged": 0.92,
}

WILTING = {
    "no wilting": 1.00,
    "slightly drooping": 0.70,
    "strongly wilted": 0.30,
}

GROWTH = {
    "normal growth": 1.00,
    "slower than usual": 0.65,
    "no visible new growth": 0.30,
}

PESTS = {
    "none noticed": 1.00,
    "a few spots / insects": 0.70,
    "many spots / insects": 0.35,
}

NUTRITION = {
    "no obvious deficiency": 0.90,
    "possibly mild deficiency": 0.60,
    "strong deficiency signs": 0.25,
}

LIGHT = {
    "shade / low light": 300.0,
    "partial sunlight": 650.0,
    "strong direct sunlight": 1000.0,
}

DURATION = {
    "today / less than 1 day": 0.5,
    "2–3 days": 2.5,
    "4–7 days": 5.5,
    "more than a week": 10.0,
}


def _pick(mapping: dict, key: Any, default: float) -> float:
    return float(mapping.get(key, default))


def map_answers_to_features(
    answers: Dict[str, Any]
) -> Dict[str, Any]:

    color = _pick(
        LEAF_COLOR, answers.get("leaf_color", "healthy green"), 1.0
    )
    coverage = _pick(
        LEAF_COVERAGE,
        answers.get("affected_leaf_coverage", "all leaves look similar"),
        1.0,
    )
    soil = _pick(
        SOIL, answers.get("soil_condition", "slightly moist"), 0.45
    )
    wilting = _pick(
        WILTING, answers.get("wilting", "no wilting"), 1.0
    )
    growth = _pick(
        GROWTH, answers.get("growth", "normal growth"), 1.0
    )
    pest = _pick(
        PESTS, answers.get("pest_signs", "none noticed"), 1.0
    )
    nutrition = _pick(
        NUTRITION,
        answers.get("nutrition_signs", "no obvious deficiency"),
        0.9,
    )
    light_key = answers.get("sunlight", "partial sunlight")
    light_lux = LIGHT.get(light_key, 650.0)
    duration_days = _pick(
        DURATION,
        answers.get("symptom_duration", "today / less than 1 day"),
        0.5,
    )

    chlorophyll = round(
        max(0.0, min(1.0, 1.0 - ((1.0 - color) * coverage))), 3
    )

    nutrient_index = round(
        max(
            0.0,
            min(1.0, nutrition * 0.65 + chlorophyll * 0.20 + growth * 0.15),
        ),
        3,
    )

    growth_rate_index = round(
        max(0.0, min(1.0, growth * 0.55 + chlorophyll * 0.25 + soil * 0.20)),
        3,
    )

    stress_intensity = round(
        max(
            0.0,
            min(
                1.0,
                (1.0 - chlorophyll) * 0.30
                + (1.0 - soil) * 0.20
                + (1.0 - wilting) * 0.20
                + (1.0 - growth) * 0.15
                + (1.0 - pest) * 0.10
                + (1.0 - nutrition) * 0.05,
            ),
        ),
        3,
    )

    yield_index = round(
        max(
            0.0,
            min(1.0, 1.0 - stress_intensity * min(duration_days / 7.0, 1.0)),
        ),
        3,
    )

    return {
        "temperature_c": float(answers.get("temperature_c", 28.0)),
        "humidity_percent": float(answers.get("humidity_percent", 60.0)),
        "soil_moisture": round(soil, 3),
        "stress_duration_hours": round(duration_days * 24.0, 1),
        "light_lux": light_lux,
        "nutrient_index": nutrient_index,
        "antioxidant_level": round(
            max(0.0, min(1.0, chlorophyll * 0.65 + nutrition * 0.35)), 3
        ),
        "chlorophyll_index": chlorophyll,
        "growth_rate_index": growth_rate_index,
        "yield_index": yield_index,
        "stress_severity_estimate": stress_intensity,
        "stress_intensity": stress_intensity,
        "wilting_index": round(1.0 - wilting, 3),
        "pest_health_index": pest,
        "feature_source": "questionnaire_estimate",
        "disclaimer": (
            "Values are estimates from questionnaire answers, not direct "
            "sensor measurements. Validate the model with real labelled data."
        ),
    }
