# ML Demand Forecasting

End-to-end practice project that forecasts product **demand (units)** from retail-style time-series data. The workflow covers exploratory analysis, feature engineering (lags and rolling statistics), an **XGBoost** regressor with time-aware hyperparameter search, serialized model artifacts, and a small **Streamlit** app for interactive predictions.

---

## Highlights

- **76,000 rows** of store–product–day records with pricing, promotions, inventory, and competitor pricing.
- **Temporal features**: 1- and 7-day demand lags, 7- and 30-day rolling demand (per store/product), plus calendar and price-vs-competitor ratio.
- **Categorical encoding**: `Category` is one-hot encoded with the first category dropped for collinearity control.
- **Validation**: `RandomizedSearchCV` with `TimeSeriesSplit` to reduce leakage across time.
- **Deployment-style UI**: Streamlit loads a pickled XGBoost model and `OneHotEncoder` for single-row inference.

---

## Tech Stack

| Area | Libraries |
|------|-----------|
| Data & EDA | pandas, NumPy, Matplotlib, Seaborn |
| ML | scikit-learn, XGBoost |
| App | Streamlit |
| Artifacts | pickle |

---

## Repository Layout

| File / folder | Purpose |
|---------------|---------|
| `demand_forecasting.csv` | Raw dataset used in `EDA.ipynb` |
| `preprocessed_demand_forecasting_data.csv` | Enriched data (calendar features, etc.) used in `machine_learning.ipynb` |
| `EDA.ipynb` | Exploratory data analysis and preprocessing steps |
| `machine_learning.ipynb` | Feature engineering, training, tuning, metrics, model export |
| `app.py` | Streamlit prediction UI |
| `xgboost Demand Model` | Serialized trained regressor (produced by the notebook; not always committed) |
| `OneHotEncoder.pkl` | Fitted encoder for `Category` (produced by the notebook; not always committed) |

> **Note:** The pickle files are generated when you run the training cells in `machine_learning.ipynb`. Add them to `.gitignore` if they are large, or use [Git LFS](https://git-lfs.com/) if you choose to version binary artifacts.

---

## Dataset (at a glance)

- **Granularity:** Daily observations per **Store ID** and **Product ID**.
- **Target:** `Demand` (integer units).
- **Examples of features:** `Price`, `Discount`, `Promotion`, `Competitor Pricing`, `Inventory Level`, `Category`, `Region`, seasonality flags, and engineered lags/rolls.

See `EDA.ipynb` for distributions, correlations, and data-quality checks on `demand_forecasting.csv`.

---

## Methodology

### 1. Exploratory analysis (`EDA.ipynb`)

Loads the raw CSV, parses dates, inspects dtypes and missing values, and builds visualizations (Seaborn/Matplotlib) to understand demand drivers and seasonality before modeling.

### 2. Feature engineering (`machine_learning.ipynb`)

Per **store–product** group, the notebook adds signals that capture short-term momentum and smoothed history:

```python
df['Date'] = pd.to_datetime(df['Date'])

df['demand_lag_1'] = df.groupby(['Store ID', 'Product ID'])['Demand'].shift(1)
df['demand_lag_7'] = df.groupby(['Store ID', 'Product ID'])['Demand'].shift(7)

df['demand_rolling_7'] = (
    df.groupby(['Store ID', 'Product ID'])['Demand'].shift(1).rolling(7).mean()
)
df['demand_rolling_30'] = (
    df.groupby(['Store ID', 'Product ID'])['Demand'].shift(1).rolling(30).mean()
)

df['price_ratio'] = df['Price'] / df['Competitor Pricing']
```

Rows with missing lag/rolling values (typically early dates per series) are dropped before training.

### 3. Encoding and model

`Category` is one-hot encoded; the fitted encoder is saved for the app:

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(drop='first', sparse_output=False)
encoded_array = encoder.fit_transform(X[['Category']])
encoded_cols = encoder.get_feature_names_out(['Category'])
X[encoded_cols] = encoded_array
X = X.drop(columns=['Category'])
```

**XGBoost** is tuned with **random search** and **time-series cross-validation** (negative MSE as scoring):

```python
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

xgb = XGBRegressor(objective='reg:squarederror', n_jobs=-1)

param_dict = {
    'n_estimators': [200, 300, 500],
    'max_depth': [3, 4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0],
    'min_child_weight': [1, 3, 5],
}

tscv = TimeSeriesSplit(n_splits=3)

random_search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_dict,
    n_iter=50,
    scoring='neg_mean_squared_error',
    cv=tscv,
    verbose=1,
    n_jobs=-1,
    random_state=42,
)
```

The notebook evaluates with metrics such as MSE, MAE, \(R^2\), and MAPE; reported figures are illustrative of model behavior on this synthetic-style dataset.

Artifacts are written with:

```python
import pickle

with open('OneHotEncoder.pkl', 'wb') as f:
    pickle.dump(encoder, f)

with open('xgboost Demand Model', 'wb') as f:
    pickle.dump(best_model, f)  # e.g. random_search.best_estimator_
```

### 4. Streamlit app (`app.py`)

The app loads the model and encoder once (cached), collects user inputs aligned with training features, applies the same one-hot transform for `Category`, and predicts demand:

```python
import pickle
import pandas as pd
import streamlit as st

@st.cache_resource
def load_artifacts():
    with open('xgboost Demand Model', 'rb') as f:
        model = pickle.load(f)
    with open('OneHotEncoder.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

model, oh_encoder = load_artifacts()

# Build input_df with columns: Price, Discounted Price, Year, Month, Day,
# price_ratio, demand_lag_1, demand_lag_7, demand_rolling_7, demand_rolling_30,
# Discount, Inventory Level, Promotion, Competitor Pricing — then:

cat_encoded = oh_encoder.transform([[category_string]])
cat_cols = oh_encoder.get_feature_names_out(['Category'])
cat_df = pd.DataFrame(cat_encoded, columns=cat_cols)
final_df = pd.concat([input_df.reset_index(drop=True), cat_df], axis=1)
prediction = model.predict(final_df)
```

---

## Setup

**Requirements:** Python 3.9+ recommended.

Install dependencies (adjust versions to match your environment):

```bash
pip install pandas numpy scikit-learn xgboost streamlit matplotlib seaborn jupyter
```

---

## How to Run

### Train / reproduce the notebook

1. Ensure `preprocessed_demand_forecasting_data.csv` is in the project root (or regenerate it via `EDA.ipynb` if your pipeline exports it).
2. Open `machine_learning.ipynb` in Jupyter and run all cells to fit the model and create `xgboost Demand Model` and `OneHotEncoder.pkl`.

### Launch the app

From the project directory (with the pickle files present):

```bash
streamlit run app.py
```

The browser UI lets you set prices, calendar fields, lag/rolling demand inputs, promotion flag, competitor price, and category, then displays a predicted demand value.

---

## Project Status

This repository is intended as a **portfolio / learning** project: clear notebooks, reproducible training steps, and a minimal UI for demonstrating inference. You can extend it with proper configuration (e.g. environment variables for paths), API packaging, or monitoring if you move toward production.

---

## License

Add a `LICENSE` file if you publish this repository publicly.
