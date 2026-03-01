# Demand Prediction System

A machine learning project for retail demand forecasting using **Linear Regression** and **Multinomial Logistic Regression** on a synthetic dataset.

## Models

| Model | Primary Metric | RMSE | MAE | CV Score |
|---|---|---|---|---|
| Linear Regression | R² = 0.9385 | 14.40 | 11.49 | 0.9191 |
| Multinomial Logit | Acc = 0.890 | — | — | 0.8962 |

## Features

**Input features:** price, competitor price, season, promotion, weekend flag, temperature, store traffic, past sales

**Engineered features:**
- `price_ratio` — price competitiveness index
- `promo_price` — promotion × price interaction
- `traffic_per_price` — store traffic per unit price
- `temp_season_interact` — summer temperature interaction

**Target variables:**
- `demand` — continuous value (Linear Regression)
- `demand_category` — Low / Medium / High (Multinomial Logit)

## Project Structure

```
demand-prediction/
├── demand_prediction.py       # Main pipeline
├── Demand_Prediction_Report.docx  # Full project report
├── requirements.txt
└── README.md
```

## Getting Started

```bash
# Clone the repo
git clone https://github.com/<your-username>/demand-prediction.git
cd demand-prediction

# Install dependencies
pip install -r requirements.txt

# Run
python demand_prediction.py
```

## Pipeline

1. **Data generation** — 1,000 synthetic samples with realistic demand dynamics
2. **Preprocessing** — one-hot encoding, feature engineering, StandardScaler
3. **Training** — OLS for regression, L-BFGS for logistic regression
4. **Evaluation** — RMSE / MAE / R² and accuracy with 5-fold cross-validation

## Reproducibility

All experiments use `random_state=42`. The scaler is fit only on training data to prevent data leakage.

## Possible Improvements

- Ridge / Lasso regularization
- Random Forest or Gradient Boosting
- Hyperparameter tuning with GridSearchCV
- SMOTE for class imbalance in the High demand category
