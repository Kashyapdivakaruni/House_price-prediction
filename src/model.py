from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


@dataclass
class TrainResult:
    model: RandomForestRegressor
    X_test: pd.DataFrame
    y_test: pd.Series
    y_pred: np.ndarray
    metrics: dict[str, float]


def train_random_forest(df: pd.DataFrame, random_state: int = 42) -> TrainResult:
    features = [
        "size_sqft",
        "bedrooms",
        "bathrooms",
        "age_years",
        "distance_to_city_km",
        "location_score",
        "garage_spaces",
    ]

    X = df[features]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    accuracy_pct = max(0.0, (1 - mape) * 100)

    metrics = {
        "mae": float(mae),
        "rmse": rmse,
        "r2": float(r2),
        "mape": float(mape),
        "accuracy_pct": float(accuracy_pct),
    }

    return TrainResult(model=model, X_test=X_test, y_test=y_test, y_pred=y_pred, metrics=metrics)


def save_model(model: RandomForestRegressor, model_path: str) -> None:
    joblib.dump(model, model_path)
