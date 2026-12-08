import pandas as pd
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
METRIC_DIR = BASE_DIR / "outputs/metrics"
FIGURE_DIR = BASE_DIR / "outputs/figures"

COMPONENTS = [32, 64, 128]
TARGET_TYPES = ["original", "log"]

# 1. Load property prices
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

train_prices = train[["property_id", "price"]]
val_prices = val[["property_id", "price"]]


# 2. Define models
def get_models():

    return {
        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        ),

        "LightGBM": LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbosity=-1,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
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


# 3. Train and evaluate models
results = []

total_start = time.time()

experiment = 0

for n in COMPONENTS:

    # Load PCA features
    train_pca = pd.read_csv(
        DATA_DIR / f"image_pca_{n}_train.csv"
    )

    val_pca = pd.read_csv(
        DATA_DIR / f"image_pca_{n}_validation.csv"
    )

    # Match features with property prices
    train_data = train_pca.merge(
        train_prices,
        on="property_id",
        how="inner",
        validate="one_to_one"
    )

    val_data = val_pca.merge(
        val_prices,
        on="property_id",
        how="inner",
        validate="one_to_one"
    )

    feature_cols = [
        col for col in train_data.columns
        if col.startswith("pca_")
    ]

    X_train = train_data[feature_cols]
    X_val = val_data[feature_cols]

    y_train = train_data["price"]
    y_val = val_data["price"]

    print(f"\n--- PCA {n} COMPONENTS ---")
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    for target_type in TARGET_TYPES:

        if target_type == "log":
            target = np.log1p(y_train)
        else:
            target = y_train

        for model_name, model in get_models().items():

            experiment += 1
            start = time.time()

            print(
                f"\n[{experiment}/24] Training "
                f"{model_name} | PCA {n} | "
                f"{target_type}"
            )

            # Train model
            model.fit(X_train, target)

            # Predict
            predictions = model.predict(X_val)

            # Convert log predictions back to euros
            if target_type == "log":
                predictions = np.expm1(predictions)

            # Prevent negative prices
            predictions = np.maximum(predictions, 0)

            # Evaluation metrics
            mae = mean_absolute_error(
                y_val, predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_val, predictions
                )
            )

            mape = mean_absolute_percentage_error(
                y_val, predictions
            ) * 100

            r2 = r2_score(y_val, predictions)

            elapsed = time.time() - start

            print(f"MAE: €{mae:,.2f}")
            print(f"RMSE: €{rmse:,.2f}")
            print(f"MAPE: {mape:.2f}%")
            print(f"R2: {r2:.4f}")
            print(f"Time: {elapsed:.2f} seconds")

            # Save trained model
            filename = (
                f"image_only_"
                f"{model_name.lower()}_"
                f"pca{n}_{target_type}.joblib"
            )

            joblib.dump(
                {
                    "model": model,
                    "pca_components": n,
                    "target_type": target_type,
                    "feature_columns": feature_cols
                },
                MODEL_DIR / filename
            )

            results.append({
                "model": model_name,
                "pca_components": n,
                "target_type": target_type,
                "mae": mae,
                "rmse": rmse,
                "mape": mape,
                "r2": r2,
                "training_time": elapsed,
                "model_file": filename
            })

            # Save results after every experiment
            pd.DataFrame(results).to_csv(
                METRIC_DIR / "image_only_comparison.csv",
                index=False
            )


# 4. Final comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("mae")

results_df.to_csv(
    METRIC_DIR / "image_only_comparison.csv",
    index=False
)

print("\n--- IMAGE-ONLY MODEL COMPARISON ---")

print(
    results_df[
        [
            "model",
            "pca_components",
            "target_type",
            "mae",
            "rmse",
            "mape",
            "r2"
        ]
    ].to_string(index=False)
)

print("\n--- BEST MODEL BY MAE ---")
print(results_df.iloc[0].to_string())


# 5. Visualize model comparison
labels = (
    results_df["model"]
    + " | PCA "
    + results_df["pca_components"].astype(str)
    + " | "
    + results_df["target_type"]
)

plt.figure(figsize=(11, 10))

plt.barh(
    labels,
    results_df["mae"] / 1000,
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.xlabel("MAE (Thousand Euros)")
plt.title("Image-Only Model Performance")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "image_only_model_comparison.png",
    dpi=300
)

plt.close()


# 6. Total execution time
total_time = time.time() - total_start

print(
    "\nTotal execution time:",
    round(total_time / 60, 2),
    "minutes"
)

print("\nImage-only training completed.")