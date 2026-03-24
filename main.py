from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data_utils import load_or_create_dataset
from src.model import save_model, train_random_forest
from src.visualization import create_visualizations


def main() -> None:
    project_root = Path(__file__).parent
    data_path = project_root / "data" / "housing_data.csv"
    output_dir = project_root / "outputs"
    plots_dir = output_dir / "plots"
    model_dir = project_root / "models"

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_or_create_dataset(data_path)

    result = train_random_forest(df)

    predictions = pd.DataFrame(
        {
            "actual_price": result.y_test.values,
            "predicted_price": result.y_pred,
            "absolute_error": (result.y_test.values - result.y_pred).astype(float).round(2),
        }
    )
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    save_model(result.model, str(model_dir / "random_forest_house_price.pkl"))

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result.metrics, f, indent=2)

    create_visualizations(
        df=df,
        y_test=result.y_test,
        y_pred=result.y_pred,
        model=result.model,
        output_dir=plots_dir,
    )

    print("\n=== House Price Prediction Project Results ===")
    print(f"Dataset rows: {len(df)}")
    print(f"MAE: {result.metrics['mae']:.2f}")
    print(f"RMSE: {result.metrics['rmse']:.2f}")
    print(f"R2 Score: {result.metrics['r2']:.4f}")
    print(f"MAPE: {result.metrics['mape'] * 100:.2f}%")
    print(f"Model Accuracy (100 - MAPE): {result.metrics['accuracy_pct']:.2f}%")

    sample_house = pd.DataFrame(
        [
            {
                "size_sqft": 2200,
                "bedrooms": 4,
                "bathrooms": 3,
                "age_years": 8,
                "distance_to_city_km": 9.5,
                "location_score": 8,
                "garage_spaces": 2,
            }
        ]
    )
    predicted_price = result.model.predict(sample_house)[0]
    print(f"\nSample House Predicted Price: {predicted_price:.2f}")
    print("Saved plots in outputs/plots and metrics in outputs/metrics.json")


if __name__ == "__main__":
    main()
