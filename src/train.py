import os
import pickle
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import boto3
import pandas as pd
from botocore.config import Config
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
TARGET = "price"
GROUP = "listing_id"
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def read_s3_csv():
    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("S3_KEY")
    endpoint_url = os.getenv("S3_ENDPOINT_URL") or None
    if not bucket or not key:
        raise ValueError("Укажите S3_BUCKET и S3_KEY.")

    config = Config(s3={"addressing_style": "path"}) if endpoint_url else None
    with closing(boto3.client("s3", endpoint_url=endpoint_url, config=config)) as s3:
        response = s3.get_object(Bucket=bucket, Key=key)
        with closing(response["Body"]) as body:
            return pd.read_csv(body)


def build_pipeline():
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=150, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def save_pipeline(pipeline, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = NamedTemporaryFile(dir=model_path.parent, suffix=".tmp", delete=False)
    temp_path = Path(artifact.name)
    try:
        with artifact:
            pickle.dump(pipeline, artifact, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.chmod(0o644)
        temp_path.replace(model_path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    data = read_s3_csv()
    missing_columns = sorted(set([TARGET, GROUP, *FEATURES]) - set(data.columns))
    if missing_columns:
        raise ValueError(f"В CSV отсутствуют столбцы: {', '.join(missing_columns)}.")

    data = data.dropna(subset=[TARGET, GROUP])
    X = data[FEATURES]
    y = data[TARGET]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_index, test_index = next(splitter.split(X, y, groups=data[GROUP]))
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    print(f"Обучающая выборка: {len(X_train)}, тестовая выборка: {len(X_test)}")

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_test, predictions):.2f}")
    print(f"R^2: {r2_score(y_test, predictions):.3f}")

    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_pipeline(pipeline, model_path)
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
