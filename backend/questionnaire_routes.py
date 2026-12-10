"""Optional FastAPI router for the questionnaire feature mapper.

In backend/main.py, add:
    from backend.questionnaire_routes import router as questionnaire_router
    app.include_router(questionnaire_router)

This endpoint maps answers on the server. It intentionally does not pretend to
run the trained neural network unless you connect it to your model's real
preprocessing and prediction pipeline.
"""
from typing import Any, Dict
from fastapi import APIRouter
from pydantic import BaseModel, Field
from backend.feature_mapper import map_answers_to_features

router = APIRouter()

class QuestionnaireRequest(BaseModel):
    answers: Dict[str, Any] = Field(default_factory=dict)
    features: Dict[str, Any] = Field(default_factory=dict)

@router.post("/questionnaire-features")
def questionnaire_features(payload: QuestionnaireRequest):
    mapped = map_answers_to_features(payload.answers)
    return {
        "status": "features_mapped",
        "features": mapped,
        "model_inference": "not_run",
        "next_step": "Pass these fields through the exact scaler and feature order used when training your stress model."
    }
