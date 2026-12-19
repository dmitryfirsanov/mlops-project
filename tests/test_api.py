import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.train import FEATURES, save_pipeline


@pytest.fixture
def api_client(fitted_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        yield client


def test_predict_returns_price(api_client, fitted_pipeline):
    payload = {"latitude": 55.75, "longitude": 37.61, "accommodates": 2}
    expected = fitted_pipeline.predict(pd.DataFrame([payload], columns=FEATURES))[0]

    response = api_client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": pytest.approx(expected)}


def test_predict_requires_longitude(api_client):
    response = api_client.post("/predict", json={"latitude": 55.75, "accommodates": 2})

    assert response.status_code == 422
    assert any(error["loc"] == ["body", "longitude"] for error in response.json()["detail"])
