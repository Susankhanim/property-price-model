import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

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

COMPONENTS = [0, 32, 64, 128]
TARGET_TYPES = ["original", "log"]

# 1. Load tabular datasets
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

# Identify validation properties with images
val_image_ids = set(
    pd.read_csv(
        DATA_DIR / "image_pca_32_validation.csv",
        usecols=["property_id"]
    )["property_id"]
)


# 2. Combine tabular and image features
def combine_features(df, n, split):

    if n == 0:
        return df.copy()

    pca = pd.read_csv(
        DATA_DIR / f"image_pca_{n}_{split}.csv"
    )

    combined = df.merge(
        pca,
        on="property_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    combined["image_available"] = (
        combined["_merge"] == "both"
    ).astype(int)

    combined = combined.drop(columns=["_merge"])

    pca_cols = [
        f"pca_{i}" for i in range(n)
    ]

    combined[pca_cols] = (
        combined[pca_cols].fillna(0)
    )

    return combined


# 3. Define preprocessing
def get_preprocessor(X):

    categorical_cols = [
        "location",
        "property_type"
    ]

    numeric_cols = [
        col for col in X.columns
        if col not in categorical_cols
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        (
            "categorical",
            categorical_pipeline,
            categorical_cols
        )
    ])


# 4. Define regression models
def get_models():

    return {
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


# 5. Evaluation function
def evaluate(y_true, predictions):

    return {
        "mae": mean_absolute_error(
            y_true, predictions
        ),

        "rmse": np.sqrt(
            mean_squared_error(
                y_true, predictions
            )
        ),

        "mape": mean_absolute_percentage_error(
            y_true, predictions
        ) * 100,

        "r2": r2_score(
            y_true, predictions
        )
    }


# 6. Training experiments
results = []
experiment = 0

total_start = time.time()

for n in COMPONENTS:

    train_data = combine_features(
        train, n, "train"
    )

    val_data = combine_features(
        val, n, "validation"
    )

    feature_cols = [
        col for col in train_data.columns
        if col not in [
            "property_id",
            "price",
            "log_price"
        ]
    ]

    X_train = train_data[feature_cols]
    X_val = val_data[feature_cols]

    y_train = train_data["price"]
    y_val = val_data["price"]

    # Same validation properties for image-only comparison
    image_mask = val_data["property_id"].isin(
        val_image_ids
    ).to_numpy()

    configuration = (
        "Tabular only"
        if n == 0
        else f"Tabular + PCA {n}"
    )

    print(f"\n--- {configuration} ---")
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    for target_type in TARGET_TYPES:

        target = (
            np.log1p(y_train)
            if target_type == "log"
            else y_train
        )

        for model_name, model in get_models().items():

            experiment += 1
            start = time.time()

            print(
                f"\n[{experiment}/24] "
                f"{model_name} | "
                f"{configuration} | "
                f"{target_type}"
            )

            # Build complete pipeline
            pipeline = Pipeline([
                (
                    "preprocessor",
                    get_preprocessor(X_train)
                ),
                ("model", model)
            ])

            # Train
            pipeline.fit(X_train, target)

            # Predict
            predictions = pipeline.predict(X_val)

            if target_type == "log":
                predictions = np.expm1(predictions)

            predictions = np.maximum(
                predictions, 0
            )

            # Evaluate all validation properties
            metrics = evaluate(
                y_val, predictions
            )

            # Evaluate properties with images only
            image_metrics = evaluate(
                y_val.to_numpy()[image_mask],
                predictions[image_mask]
            )

            elapsed = time.time() - start

            print(f"MAE: €{metrics['mae']:,.2f}")
            print(f"RMSE: €{metrics['rmse']:,.2f}")
            print(f"MAPE: {metrics['mape']:.2f}%")
            print(f"R2: {metrics['r2']:.4f}")

            print(
                f"MAE (with images only): "
                f"€{image_metrics['mae']:,.2f}"
            )

            print(
                f"MAPE (with images only): "
                f"{image_metrics['mape']:.2f}%"
            )

            print(f"Time: {elapsed:.2f} seconds")

            # Save trained model
            filename = (
                f"multimodal_"
                f"{model_name.lower()}_"
                f"pca{n}_{target_type}.joblib"
            )

            joblib.dump(
                {
                    "pipeline": pipeline,
                    "pca_components": n,
                    "target_type": target_type,
                    "feature_columns": feature_cols
                },
                MODEL_DIR / filename
            )

            results.append({
                "configuration": configuration,
                "model": model_name,
                "pca_components": n,
                "target_type": target_type,
                **metrics,

                "image_mae": image_metrics["mae"],
                "image_rmse": image_metrics["rmse"],
                "image_mape": image_metrics["mape"],
                "image_r2": image_metrics["r2"],

                "training_time": elapsed,
                "model_file": filename
            })

            # Save after every experiment
            pd.DataFrame(results).to_csv(
                METRIC_DIR / "multimodal_comparison.csv",
                index=False
            )


# 7. Final comparison
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("mae")

results_df.to_csv(
    METRIC_DIR / "multimodal_comparison.csv",
    index=False
)

print("\n--- MULTIMODAL MODEL COMPARISON ---")

print(
    results_df[
        [
            "configuration",
            "model",
            "target_type",
            "mae",
            "rmse",
            "mape",
            "r2"
        ]
    ].to_string(index=False)
)

# 8. Best model from each configuration
print("\n--- BEST MODEL PER CONFIGURATION ---")

best_per_config = (
    results_df
    .groupby("configuration", sort=False)
    .head(1)
    .sort_values("mae")
)

print(
    best_per_config[
        [
            "configuration",
            "model",
            "target_type",
            "mae",
            "rmse",
            "mape",
            "r2"
        ]
    ].to_string(index=False)
)

# 9. Compare on properties with images
print("\n--- SAME IMAGE VALIDATION SUBSET ---")

print(
    results_df[
        [
            "configuration",
            "model",
            "target_type",
            "image_mae",
            "image_rmse",
            "image_mape",
            "image_r2"
        ]
    ].sort_values("image_mae").head(10)
    .to_string(index=False)
)

# 10. Best overall model
print("\n--- BEST OVERALL MODEL BY MAE ---")
print(results_df.iloc[0].to_string())

total_time = time.time() - total_start

print(
    "\nTotal execution time:",
    round(total_time / 60, 2),
    "minutes"
)

print("\nMultimodal training completed.")