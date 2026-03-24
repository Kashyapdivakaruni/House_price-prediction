# House Price Prediction (Pure Python + Machine Learning)

This project predicts house prices using multiple features such as:
- Size (sqft)
- Number of bedrooms
- Number of bathrooms
- House age
- Distance to city center
- Location score
- Garage spaces

Model used:
- Random Forest Regressor

The project includes:
- Data loading/generation
- Model training and evaluation
- Accuracy and error metrics
- Graphs/visualizations
- Saved model and predictions

## Project Structure

```
pa project/
|-- data/
|   `-- housing_data.csv (auto-created if missing)
|-- models/
|   `-- random_forest_house_price.pkl
|-- outputs/
|   |-- metrics.json
|   |-- predictions.csv
|   `-- plots/
|       |-- 01_price_vs_size.png
|       |-- 02_correlation_heatmap.png
|       |-- 03_actual_vs_predicted.png
|       `-- 04_feature_importance.png
|-- src/
|   |-- data_utils.py
|   |-- model.py
|   `-- visualization.py
|-- app.py
|-- main.py
`-- requirements.txt
```

## Setup and Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the project:

```bash
python main.py
```

3. Run the website (recommended):

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit in your browser (usually http://localhost:8501).

## Metrics Reported

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R2 Score
- MAPE (Mean Absolute Percentage Error)
- Accuracy (%) = `100 - MAPE%`

## Notes

- If `data/housing_data.csv` does not exist, a synthetic dataset is generated automatically.
- You can replace the CSV with your own real housing data using the same column names.
- The website lets users enter features and get predictions with model graphs directly on the page.
