import json
import logging
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_VERSION = "week1-v1"
API_VERSION = "1.0.0"


APP_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    APP_DIR / "ml_platform" / "training" / "churn" / "models" / "churn_pipeline.joblib"
)

FEATURES_PATH = (
    APP_DIR / "ml_platform" / "training" / "churn" / "models" / "feature_names.json"
)


app = FastAPI(
    title="Ishango Telecom Churn API",
    version=API_VERSION,
    description="Week 1 production API for telecom churn prediction.",
)


class PredictionRequest(BaseModel):
    call_failure: int = Field(ge=0, description="Number of failed calls")
    complains: int = Field(ge=0, le=1, description="Customer complaint flag")
    subscription_length: int = Field(ge=0)
    charge_amount: float = Field(ge=0)
    seconds_of_use: float = Field(ge=0)
    frequency_of_use: float = Field(ge=0)
    frequency_of_sms: float = Field(ge=0)
    distinct_called_numbers: float = Field(ge=0)
    age_group: int = Field(ge=0)
    tariff_plan: int = Field(ge=0)
    status: int = Field(ge=0)
    age: int = Field(ge=0)
    customer_value: float = Field(ge=0)


class PredictionResponse(BaseModel):
    prediction: int
    churn_probability: float
    model_version: str
    request_id: str


if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model artifact not found at {MODEL_PATH}. "
        "Run the Week 1 anchor training step first."
    )

if not FEATURES_PATH.exists():
    raise RuntimeError(f"Feature metadata not found at {FEATURES_PATH}.")


model = joblib.load(MODEL_PATH)
feature_names = json.loads(FEATURES_PATH.read_text())
logger.info(
    "model_loaded model_version=%s feature_count=%s",
    MODEL_VERSION,
    len(feature_names),
)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "telecom-churn-api",
        "model_version": MODEL_VERSION,
        "api_version": API_VERSION,
    }


@app.post(
    "/predictions",
    response_model=PredictionResponse,
)
def predict(
    payload: PredictionRequest,
    response: Response,
) -> PredictionResponse:

    request_id = str(uuid4())
    response.headers["X-Request-ID"] = request_id

    api_values = {
        "Call  Failure": payload.call_failure,
        "Complains": payload.complains,
        "Subscription  Length": payload.subscription_length,
        "Charge  Amount": payload.charge_amount,
        "Seconds of Use": payload.seconds_of_use,
        "Frequency of use": payload.frequency_of_use,
        "Frequency of SMS": payload.frequency_of_sms,
        "Distinct Called Numbers": payload.distinct_called_numbers,
        "Age Group": payload.age_group,
        "Tariff Plan": payload.tariff_plan,
        "Status": payload.status,
        "Age": payload.age,
        "Customer Value": payload.customer_value,
    }

    try:
        row = pd.DataFrame(
            [[api_values[name] for name in feature_names]],
            columns=feature_names,
        )

        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][1])

    except Exception as exc:
        logger.exception("prediction_failed request_id=%s", request_id)
        raise HTTPException(
            status_code=500,
            detail="Prediction service failed to process the request.",
            headers={"X-Request-ID": request_id},
        ) from exc

    logger.info(
        "prediction_completed request_id=%s prediction=%s model_version=%s",
        request_id,
        prediction,
        MODEL_VERSION,
    )

    return PredictionResponse(
        prediction=prediction,
        churn_probability=round(probability, 4),
        model_version=MODEL_VERSION,
        request_id=request_id,
    )
