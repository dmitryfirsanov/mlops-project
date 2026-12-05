import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict


class ListingFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str | None = None
    property_type: str | None = None
    room_type: str | None = None


class Prediction(BaseModel):
    prediction: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    with model_path.open("rb") as artifact:
        app.state.pipeline = pickle.load(artifact)
    yield


app = FastAPI(title="Прогноз цены аренды", lifespan=lifespan)


@app.post("/predict")
def predict(features: ListingFeatures, request: Request) -> Prediction:
    row = {
        name: float("nan") if value is None else value
        for name, value in features.model_dump().items()
    }
    prediction = request.app.state.pipeline.predict(pd.DataFrame([row]))
    return Prediction(prediction=float(prediction[0]))
