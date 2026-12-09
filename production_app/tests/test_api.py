from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import api.main as main_module
from api.main import API_VERSION, MODEL_VERSION, app

client = TestClient(app)


VALID_PAYLOAD = {
    "call_failure": 3,
    "complains": 0,
    "subscription_length": 24,
    "charge_amount": 2,
    "seconds_of_use": 4500,
    "frequency_of_use": 65,
    "frequency_of_sms": 20,
    "distinct_called_numbers": 18,
    "age_group": 2,
    "tariff_plan": 1,
    "status": 1,
    "age": 30,
    "customer_value": 420.5,
}


def test_health_returns_version_metadata() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "telecom-churn-api"
    assert body["model_version"] == MODEL_VERSION
    assert body["api_version"] == API_VERSION


def test_valid_prediction_contract_and_probability_range() -> None:
    response = client.post("/predictions", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()

    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["model_version"] == MODEL_VERSION

    # Prove request_id is a valid non-empty UUID string
    parsed_uuid = UUID(body["request_id"])
    assert str(parsed_uuid) == body["request_id"]


def test_invalid_negative_input_is_rejected() -> None:
    invalid_payload = {**VALID_PAYLOAD, "call_failure": -1}

    response = client.post("/predictions", json=invalid_payload)

    assert response.status_code == 422


def test_invalid_complains_out_of_bounds_is_rejected() -> None:
    invalid_payload = {**VALID_PAYLOAD, "complains": 2}

    response = client.post("/predictions", json=invalid_payload)

    assert response.status_code == 422


def test_missing_required_field_is_rejected() -> None:
    incomplete_payload = {
        key: value for key, value in VALID_PAYLOAD.items() if key != "customer_value"
    }

    response = client.post("/predictions", json=incomplete_payload)

    assert response.status_code == 422


def test_inference_failure_returns_controlled_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_predict(_features: object) -> list[int]:
        raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(main_module.model, "predict", broken_predict)

    response = client.post("/predictions", json=VALID_PAYLOAD)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Prediction service failed to process the request."
    }


def test_x_request_id_header_present_on_success_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Success path: X-Request-ID header must match JSON body request_id
    ok_response = client.post("/predictions", json=VALID_PAYLOAD)
    assert ok_response.status_code == 200
    header_id = ok_response.headers.get("X-Request-ID")
    assert header_id is not None
    assert header_id == ok_response.json()["request_id"]

    # 2. Error path: X-Request-ID header must still be returned on a 500 failure
    def broken_predict(_features: object) -> list[int]:
        raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(main_module.model, "predict", broken_predict)

    err_response = client.post("/predictions", json=VALID_PAYLOAD)
    assert err_response.status_code == 500
    err_header_id = err_response.headers.get("X-Request-ID")
    assert err_header_id is not None
    assert str(UUID(err_header_id)) == err_header_id
