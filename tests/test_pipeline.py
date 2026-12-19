import pickle

import numpy as np
import pytest

from src.train import FEATURES, NUMERIC_FEATURES, save_pipeline


def test_pipeline_transforms_and_predicts(fitted_pipeline, listings):
    features = listings.loc[[0, 1], FEATURES].copy()
    features.loc[0, "bathrooms"] = np.nan
    features.loc[0, "property_type"] = "Unseen type"
    features.loc[1, "room_type"] = None

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(features)
    predictions = fitted_pipeline.predict(features)

    assert transformed.shape[0] == len(features)
    assert transformed[0, NUMERIC_FEATURES.index("bathrooms")] == pytest.approx(2.0)
    assert predictions.shape == (len(features),)
    assert np.isfinite(predictions).all()


def test_pipeline_predictions_match_after_loading(fitted_pipeline, listings, tmp_path):
    model_path = tmp_path / "artifacts" / "model.pkl"
    features = listings[FEATURES]
    save_pipeline(fitted_pipeline, model_path)

    with model_path.open("rb") as artifact:
        restored_pipeline = pickle.load(artifact)

    np.testing.assert_array_equal(
        restored_pipeline.predict(features),
        fitted_pipeline.predict(features),
    )
