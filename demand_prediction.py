"""
Demand Prediction System
========================
Linear Regression and Multinomial Logit models for demand forecasting.
Fully pipelined project running on synthetic retail data.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, accuracy_score
)
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────

def generate_synthetic_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a realistic retail demand dataset.
    Features: price, season, promotion, weekend flag, competitor price, past sales, etc.
    """
    rng = np.random.default_rng(random_state)

    price             = rng.uniform(10, 100, n_samples)
    competitor_price  = price * rng.uniform(0.8, 1.3, n_samples)
    season            = rng.choice(["Spring", "Summer", "Autumn", "Winter"], n_samples)
    promotion         = rng.integers(0, 2, n_samples)
    is_weekend        = rng.integers(0, 2, n_samples)
    temperature       = rng.uniform(-5, 40, n_samples)
    store_traffic     = rng.uniform(100, 1000, n_samples)
    past_sales        = rng.uniform(50, 500, n_samples)

    season_effect = np.where(season == "Summer",  30,
                    np.where(season == "Winter", -20,
                    np.where(season == "Spring",  10, 0)))

    demand = (
        200
        - 1.5  * price
        + 0.8  * competitor_price
        + season_effect
        + 40   * promotion
        + 20   * is_weekend
        + 0.3  * temperature
        + 0.15 * store_traffic
        + 0.1  * past_sales
        + rng.normal(0, 15, n_samples)
    ).clip(0)

    demand_category = pd.cut(demand, bins=3, labels=["Low", "Medium", "High"])

    return pd.DataFrame({
        "price":            price,
        "competitor_price": competitor_price,
        "season":           season,
        "promotion":        promotion,
        "is_weekend":       is_weekend,
        "temperature":      temperature,
        "store_traffic":    store_traffic,
        "past_sales":       past_sales,
        "demand":           demand,
        "demand_category":  demand_category,
    })


# ─────────────────────────────────────────────
# 2. PREPROCESSING & FEATURE ENGINEERING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """One-hot encoding, feature engineering, scaling, and train/test split."""
    df = df.copy()

    df["price_ratio"]          = df["price"] / df["competitor_price"]
    df["promo_price"]          = df["promotion"] * df["price"]
    df["traffic_per_price"]    = df["store_traffic"] / (df["price"] + 1)
    df["temp_season_interact"] = df["temperature"] * (df["season"] == "Summer").astype(int)

    df = pd.get_dummies(df, columns=["season"], drop_first=True)

    feature_cols = [c for c in df.columns if c not in ("demand", "demand_category")]
    X      = df[feature_cols]
    y_reg  = df["demand"]
    y_clf  = df["demand_category"]

    le = LabelEncoder()
    y_clf_enc = le.fit_transform(y_clf)

    X_train, X_test, yr_train, yr_test, yc_train, yc_test = train_test_split(
        X, y_reg, y_clf_enc, test_size=0.2, random_state=42
    )

    scaler      = StandardScaler()
    X_train_s   = scaler.fit_transform(X_train)
    X_test_s    = scaler.transform(X_test)

    return X_train_s, X_test_s, yr_train, yr_test, yc_train, yc_test, le, scaler, X.columns.tolist()


# ─────────────────────────────────────────────
# 3. MODEL TRAINING
# ─────────────────────────────────────────────

def train_linear_regression(X_train, X_test, y_train, y_test):
    """Train and evaluate a Linear Regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    cv     = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2  = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2").mean()

    return model, y_pred, {"RMSE": rmse, "MAE": mae, "R2": r2, "CV_R2": cv_r2}


def train_multinomial_logit(X_train, X_test, y_train, y_test, label_encoder):
    """Train and evaluate a Multinomial Logistic Regression model."""
    model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        output_dict=True
    )

    cv      = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc  = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()

    return model, y_pred, {"Accuracy": acc, "CV_Accuracy": cv_acc, "Report": report}


# ─────────────────────────────────────────────
# 4. RESULTS
# ─────────────────────────────────────────────

def print_results(lr_metrics: dict, mnl_metrics: dict, label_encoder: LabelEncoder):
    sep = "=" * 55

    print(f"\n{sep}")
    print("  DEMAND PREDICTION SYSTEM — RESULTS")
    print(sep)

    print("\n[Linear Regression]")
    print(f"  RMSE  : {lr_metrics['RMSE']:.4f}")
    print(f"  MAE   : {lr_metrics['MAE']:.4f}")
    print(f"  R2    : {lr_metrics['R2']:.4f}")
    print(f"  CV R2 : {lr_metrics['CV_R2']:.4f}  (5-fold)")

    print("\n[Multinomial Logit]")
    print(f"  Accuracy    : {mnl_metrics['Accuracy']:.4f}")
    print(f"  CV Accuracy : {mnl_metrics['CV_Accuracy']:.4f}  (5-fold)")
    print("\n  Per-class metrics:")
    for cls in label_encoder.classes_:
        r = mnl_metrics["Report"].get(cls, {})
        print(f"    {cls:8s} -> Precision: {r.get('precision', 0):.3f}  "
              f"Recall: {r.get('recall', 0):.3f}  "
              f"F1: {r.get('f1-score', 0):.3f}")

    print(f"\n{sep}\n")

    summary = pd.DataFrame({
        "Model":          ["Linear Regression", "Multinomial Logit"],
        "Primary Metric": [f"R2  = {lr_metrics['R2']:.4f}", f"Acc = {mnl_metrics['Accuracy']:.4f}"],
        "RMSE":           [f"{lr_metrics['RMSE']:.4f}", "—"],
        "MAE":            [f"{lr_metrics['MAE']:.4f}",  "—"],
        "CV Score":       [f"{lr_metrics['CV_R2']:.4f}", f"{mnl_metrics['CV_Accuracy']:.4f}"],
    })
    print(summary.to_string(index=False))
    print()


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────

def main():
    df = generate_synthetic_data(n_samples=1000)

    X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te, le, scaler, feature_names = preprocess(df)

    lr_model,  lr_pred,  lr_metrics  = train_linear_regression(X_tr, X_te, yr_tr, yr_te)
    mnl_model, mnl_pred, mnl_metrics = train_multinomial_logit(X_tr, X_te, yc_tr, yc_te, le)

    print_results(lr_metrics, mnl_metrics, le)

    return df, lr_metrics, mnl_metrics, le


if __name__ == "__main__":
    main()
