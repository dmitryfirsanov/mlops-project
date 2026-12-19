import pandas as pd
import pytest

from src.train import FEATURES, TARGET, build_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame(
        {
            "latitude": [55.75, 55.76, 55.77],
            "longitude": [37.61, 37.62, 37.63],
            "accommodates": [2, 4, 3],
            "bathrooms": [1.0, 3.0, None],
            "bedrooms": [1, 2, 2],
            "beds": [1, 3, 2],
            "minimum_nights": [1, 2, 1],
            "neighbourhood_cleansed": ["Центр", "Север", "Центр"],
            "property_type": ["Apartment", "House", "Apartment"],
            "room_type": ["Entire home/apt", "Entire home/apt", None],
            "price": [100.0, 190.0, 145.0],
        }
    )


@pytest.fixture
def fitted_pipeline(listings):
    pipeline = build_pipeline().set_params(model__n_estimators=5, model__n_jobs=1)
    return pipeline.fit(listings[FEATURES], listings[TARGET])
