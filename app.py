from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_utils import load_or_create_dataset
from src.model import train_random_forest

sns.set_theme(style="whitegrid")


@st.cache_data
def get_dataset() -> pd.DataFrame:
    data_path = Path("data") / "housing_data.csv"
    return load_or_create_dataset(data_path)


@st.cache_resource
def train_model(df: pd.DataFrame):
    return train_random_forest(df)


def render_kpis(metrics: dict[str, float]) -> None:
    col1, col2, col3 = st.columns(3)
    col1.metric("R2 Score", f"{metrics['r2']:.4f}")
    col2.metric("MAE", f"{metrics['mae']:.2f}")
    col3.metric("Accuracy (100 - MAPE)", f"{metrics['accuracy_pct']:.2f}%")


def plot_price_vs_size(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sample_df = df.sample(min(350, len(df)), random_state=42)
    sns.scatterplot(
        data=sample_df,
        x="size_sqft",
        y="price",
        hue="bedrooms",
        palette="viridis",
        alpha=0.8,
        ax=ax,
    )
    ax.set_title("Price vs Size")
    ax.set_xlabel("Size (sqft)")
    ax.set_ylabel("Price")
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(y_test: pd.Series, y_pred):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    pred_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
    sns.scatterplot(data=pred_df, x="Actual", y="Predicted", alpha=0.75, ax=ax)
    min_v = min(pred_df["Actual"].min(), pred_df["Predicted"].min())
    max_v = max(pred_df["Actual"].max(), pred_df["Predicted"].max())
    ax.plot([min_v, max_v], [min_v, max_v], color="red", linestyle="--", linewidth=2)
    ax.set_title("Actual vs Predicted")
    fig.tight_layout()
    return fig


def plot_feature_importance(df: pd.DataFrame, model):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    importance = pd.Series(model.feature_importances_, index=df.drop(columns=["price"]).columns)
    importance = importance.sort_values(ascending=False)
    sns.barplot(
        x=importance.values,
        y=importance.index,
        hue=importance.index,
        palette="mako",
        legend=False,
        ax=ax,
    )
    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="YlGnBu", fmt=".2f", square=True, ax=ax)
    ax.set_title("Feature Correlation")
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")

    st.title("House Price Prediction Website")
    st.write("Enter house details and get an instant price prediction using a Random Forest model.")

    df = get_dataset()
    result = train_model(df)

    st.subheader("Model Performance")
    render_kpis(result.metrics)

    st.subheader("Enter House Features")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            size_sqft = st.number_input("Size (sqft)", min_value=300, max_value=10000, value=2000, step=50)
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=8, value=2, step=1)

        with col2:
            age_years = st.number_input("Age (years)", min_value=0, max_value=100, value=10, step=1)
            distance_to_city_km = st.number_input(
                "Distance to City (km)", min_value=0.5, max_value=80.0, value=10.0, step=0.5
            )
            location_score = st.slider("Location Score", min_value=1, max_value=10, value=7)

        with col3:
            garage_spaces = st.number_input("Garage Spaces", min_value=0, max_value=5, value=1, step=1)

        submitted = st.form_submit_button("Predict House Price")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "size_sqft": int(size_sqft),
                    "bedrooms": int(bedrooms),
                    "bathrooms": int(bathrooms),
                    "age_years": int(age_years),
                    "distance_to_city_km": float(distance_to_city_km),
                    "location_score": int(location_score),
                    "garage_spaces": int(garage_spaces),
                }
            ]
        )
        prediction = result.model.predict(input_df)[0]
        st.success(f"Estimated House Price: ${prediction:,.2f}")

        st.write("Input Summary")
        st.dataframe(input_df, use_container_width=True)

    st.subheader("Visualizations")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.pyplot(plot_price_vs_size(df), use_container_width=True)
        st.pyplot(plot_actual_vs_predicted(result.y_test, result.y_pred), use_container_width=True)

    with chart_col2:
        st.pyplot(plot_feature_importance(df, result.model), use_container_width=True)
        st.pyplot(plot_correlation_heatmap(df), use_container_width=True)

    st.caption("Dataset is loaded from data/housing_data.csv (auto-generated if missing).")


if __name__ == "__main__":
    main()
