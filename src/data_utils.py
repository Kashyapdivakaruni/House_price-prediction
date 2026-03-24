from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_housing_data(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic housing dataset for demonstration."""
    rng = np.random.default_rng(random_state)

    size_sqft = rng.normal(loc=1850, scale=550, size=n_samples).clip(500, 5000)
    bedrooms = rng.integers(1, 7, size=n_samples)
    bathrooms = rng.integers(1, 5, size=n_samples)
    age_years = rng.integers(0, 45, size=n_samples)
    distance_to_city_km = rng.normal(loc=12, scale=8, size=n_samples).clip(1, 45)
    location_score = rng.integers(1, 11, size=n_samples)
    garage_spaces = rng.integers(0, 3, size=n_samples)

    # A pricing function with noise to mimic market variability.
    noise = rng.normal(loc=0, scale=35000, size=n_samples)
    price = (
        (size_sqft * 290)
        + (bedrooms * 17000)
        + (bathrooms * 22000)
        - (age_years * 1300)
        - (distance_to_city_km * 4800)
        + (location_score * 24000)
        + (garage_spaces * 10000)
        + noise
    )

    price = np.maximum(price, 45000)

    return pd.DataFrame(
        {
            "size_sqft": size_sqft.round(0).astype(int),
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age_years,
            "distance_to_city_km": distance_to_city_km.round(2),
            "location_score": location_score,
            "garage_spaces": garage_spaces,
            "price": price.round(2),
        }
    )


def load_or_create_dataset(csv_path: Path, n_samples: int = 1200) -> pd.DataFrame:
    """Load dataset from disk, or create and persist one if missing."""
    if csv_path.exists():
        return pd.read_csv(csv_path)

    df = generate_synthetic_housing_data(n_samples=n_samples)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df
