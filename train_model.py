"""
Train a mileage (km/l) model on Indian cars.

Run:  python train_model.py
Reads data/indian_cars.csv and saves indian_mileage_model.pkl.

Note: for CNG cars, mileage is km per kg (that is how ARAI reports it).
"""
import os
import pickle

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "indian_cars.csv")
MODEL_FILE = os.path.join(BASE_DIR, "indian_mileage_model.pkl")

NUMERIC = ["engine_cc", "cylinders", "power_bhp", "kerb_weight_kg"]
CATEGORICAL = ["fuel", "transmission"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "mileage_kmpl"


def make_pipeline(regressor):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", pre), ("model", regressor)])


def main():
    df = pd.read_csv(DATA_FILE)
    X, y = df[FEATURES], df[TARGET]
    print(f"Loaded {len(df)} cars from {DATA_FILE}\n")

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    # 5-fold cross validation: every car is predicted by a model that never saw it
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    print(f"{'Model':<20}{'MAE (km/l)':>12}{'R2':>8}")
    for name, reg in candidates.items():
        pred = cross_val_predict(make_pipeline(reg), X, y, cv=cv)
        mae, r2 = mean_absolute_error(y, pred), r2_score(y, pred)
        results[name] = (mae, r2)
        print(f"{name:<20}{mae:>12.2f}{r2:>8.3f}")

    best = min(results, key=lambda n: results[n][0])
    print(f"\nBest model: {best}  (average error {results[best][0]:.2f} km/l)")

    final = make_pipeline(candidates[best]).fit(X, y)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(final, f)
    print(f"Saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
