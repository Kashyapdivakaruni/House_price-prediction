from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

sns.set_theme(style="whitegrid")


def create_visualizations(
    df: pd.DataFrame,
    y_test: pd.Series,
    y_pred,
    model: RandomForestRegressor,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) Price vs Size scatter
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df.sample(min(400, len(df)), random_state=42),
        x="size_sqft",
        y="price",
        hue="bedrooms",
        palette="viridis",
        alpha=0.8,
    )
    plt.title("House Price vs Size")
    plt.xlabel("Size (sqft)")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(output_dir / "01_price_vs_size.png", dpi=160)
    plt.close()

    # 2) Correlation heatmap
    plt.figure(figsize=(9, 7))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="YlGnBu", fmt=".2f", square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "02_correlation_heatmap.png", dpi=160)
    plt.close()

    # 3) Actual vs Predicted
    pred_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=pred_df, x="Actual", y="Predicted", alpha=0.75)
    min_v = min(pred_df["Actual"].min(), pred_df["Predicted"].min())
    max_v = max(pred_df["Actual"].max(), pred_df["Predicted"].max())
    plt.plot([min_v, max_v], [min_v, max_v], color="red", linestyle="--", linewidth=2)
    plt.title("Actual vs Predicted Prices")
    plt.tight_layout()
    plt.savefig(output_dir / "03_actual_vs_predicted.png", dpi=160)
    plt.close()

    # 4) Feature importance
    importance = pd.Series(model.feature_importances_, index=df.drop(columns=["price"]).columns)
    importance = importance.sort_values(ascending=False)

    plt.figure(figsize=(9, 6))
    sns.barplot(
        x=importance.values,
        y=importance.index,
        hue=importance.index,
        palette="mako",
        legend=False,
    )
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_dir / "04_feature_importance.png", dpi=160)
    plt.close()
