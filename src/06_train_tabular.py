import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "outputs/metrics"

MODEL_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

# 2. Separate features and targets
drop_columns = ["property_id", "price", "log_price"]

X_train = train.drop(columns=drop_columns)
X_val = val.drop(columns=drop_columns)

y_train = train["price"]
y_val = val["price"]

categorical_columns = ["location", "property_type"]

numerical_columns = [
    col for col in X_train.columns
    if col not in categorical_columns
]

# 3. Preprocessing
def create_preprocessor():
    return ColumnTransformer([
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_columns
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ])

# 4. Define models
def create_models():
    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            n_jobs=-1
        ),

        "LightGBM": LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbosity=-1,
            n_jobs=-1
        ),

        "CatBoost": CatBoostRegressor(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=False,
            allow_writing_files=False
        )
    }

# 5. Train and evaluate
results = []

for target_type in ["original", "log"]:

    target = (
        np.log1p(y_train)
        if target_type == "log"
        else y_train
    )

    for name, model in create_models().items():

        print(f"\nTraining: {name} ({target_type})")

        start = time.time()

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", model)
        ])

        pipeline.fit(X_train, target)

        predictions = pipeline.predict(X_val)

        if target_type == "log":
            predictions = np.expm1(predictions)

        predictions = np.maximum(predictions, 0)

        mae = mean_absolute_error(y_val, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        mape = mean_absolute_percentage_error(
            y_val, predictions
        ) * 100

        r2 = r2_score(y_val, predictions)

        elapsed = time.time() - start

        results.append({
            "model": name,
            "target": target_type,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape,
            "R2": r2,
            "time_seconds": elapsed
        })

        print(f"MAE:  {mae:,.2f} EUR")
        print(f"RMSE: {rmse:,.2f} EUR")
        print(f"MAPE: {mape:.2f}%")
        print(f"R2:   {r2:.4f}")
        print(f"Time: {elapsed:.2f} seconds")

        filename = (
            name.lower().replace(" ", "_")
            + f"_{target_type}.joblib"
        )

        joblib.dump({
            "pipeline": pipeline,
            "target_type": target_type,
            "feature_columns": X_train.columns.tolist()
        }, MODEL_DIR / filename)

# 6. Compare models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

results_df.to_csv(
    METRICS_DIR / "tabular_model_comparison.csv",
    index=False
)

print("\n--- FINAL MODEL COMPARISON ---")
print(results_df.round(4).to_string(index=False))

print("\nAll models saved successfully.")