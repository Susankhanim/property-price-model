import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path
from sklearn.base import clone

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
METRIC_DIR = BASE_DIR / "outputs/metrics"

# 1. Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

CONFIGURATIONS = [
    ("lightgbm", 0),
    ("lightgbm", 32),
    ("lightgbm", 64),
    ("xgboost", 0),
    ("xgboost", 32)
]

# 2. Hyperparameter configurations
LIGHTGBM_PARAMS = [
    {},

    {
        "n_estimators": 1000,
        "learning_rate": 0.02,
        "num_leaves": 31
    },

    {
        "n_estimators": 800,
        "learning_rate": 0.03,
        "num_leaves": 63
    },

    {
        "n_estimators": 1000,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 5,
        "min_child_samples": 30
    },

    {
        "n_estimators": 800,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "colsample_bytree": 0.8
    },

    {
        "n_estimators": 1200,
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 40,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8
    }
]

XGBOOST_PARAMS = [
    {},

    {
        "n_estimators": 1000,
        "learning_rate": 0.02,
        "max_depth": 6
    },

    {
        "n_estimators": 800,
        "learning_rate": 0.03,
        "max_depth": 4
    },

    {
        "n_estimators": 800,
        "learning_rate": 0.03,
        "max_depth": 8
    },

    {
        "n_estimators": 1000,
        "learning_rate": 0.03,
        "max_depth": 5,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "colsample_bytree": 0.8
    },

    {
        "n_estimators": 1200,
        "learning_rate": 0.02,
        "max_depth": 5,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 3.0
    }
]

# 3. Combine tabular and image features
def combine_features(df, n, split):

    df = df.reset_index(drop=True).copy()

    if n == 0:
        return df

    pca = pd.read_csv(
        DATA_DIR / f"image_pca_{n}_{split}.csv"
    )

    pca = pca.set_index(
        "property_id",
        verify_integrity=True
    )

    image_available = df["property_id"].isin(
        pca.index
    ).astype(int)

    image_features = (
        pca.reindex(df["property_id"])
        .fillna(0)
        .reset_index(drop=True)
    )

    return pd.concat(
        [
            df,
            image_features,
            image_available.rename("image_available")
        ],
        axis=1
    ).copy()


# 4. Evaluation function
def evaluate(y_true, predictions):

    return {
        "mae": mean_absolute_error(
            y_true, predictions
        ),
        "rmse": np.sqrt(
            mean_squared_error(y_true, predictions)
        ),
        "mape": mean_absolute_percentage_error(
            y_true, predictions
        ) * 100,
        "r2": r2_score(
            y_true, predictions
        )
    }


# 5. Validation properties with images
val_image_ids = set(
    pd.read_csv(
        DATA_DIR / "image_pca_32_validation.csv",
        usecols=["property_id"]
    )["property_id"]
)

results = []
experiment = 0

total_experiments = len(CONFIGURATIONS) * 6
total_start = time.time()

# 6. Hyperparameter tuning
for model_name, n in CONFIGURATIONS:

    print(f"\n--- {model_name.upper()} | PCA {n} ---")

    train_data = combine_features(train, n, "train")
    val_data = combine_features(val, n, "validation")

    # Load previous model configuration
    artifact = joblib.load(
        MODEL_DIR /
        f"multimodal_{model_name}_pca{n}_log.joblib"
    )

    feature_cols = artifact["feature_columns"]

    X_train = train_data[feature_cols]
    X_val = val_data[feature_cols]

    y_train = train_data["price"]
    y_val = val_data["price"]

    target = np.log1p(y_train)

    image_mask = val_data["property_id"].isin(
        val_image_ids
    ).to_numpy()

    parameter_sets = (
        LIGHTGBM_PARAMS
        if model_name == "lightgbm"
        else XGBOOST_PARAMS
    )

    best_mae = float("inf")

    for trial, params in enumerate(
        parameter_sets, start=1
    ):

        experiment += 1
        start = time.time()

        print(
            f"\n[{experiment}/{total_experiments}] "
            f"{model_name} | PCA {n} | Trial {trial}"
        )

        # Create an unfitted copy of the pipeline
        pipeline = clone(artifact["pipeline"])

        # Update model hyperparameters
        pipeline.set_params(
            **{
                f"model__{key}": value
                for key, value in params.items()
            }
        )

        # Train model
        pipeline.fit(X_train, target)

        # Predict in original price scale
        predictions = np.maximum(
            np.expm1(pipeline.predict(X_val)),
            0
        )

        metrics = evaluate(y_val, predictions)

        image_metrics = evaluate(
            y_val.to_numpy()[image_mask],
            predictions[image_mask]
        )

        elapsed = time.time() - start

        print(f"MAE: €{metrics['mae']:,.2f}")
        print(f"RMSE: €{metrics['rmse']:,.2f}")
        print(f"MAPE: {metrics['mape']:.2f}%")
        print(f"R2: {metrics['r2']:.4f}")
        print(f"Time: {elapsed:.2f} seconds")

        results.append({
            "model": model_name,
            "pca_components": n,
            "trial": trial,
            **metrics,
            "image_mae": image_metrics["mae"],
            "image_mape": image_metrics["mape"],
            "parameters": str(params),
            "training_time": elapsed
        })

        # Save best model for each configuration
        if metrics["mae"] < best_mae:

            best_mae = metrics["mae"]

            filename = (
                f"tuned_{model_name}_pca{n}_log.joblib"
            )

            joblib.dump(
                {
                    "pipeline": pipeline,
                    "pca_components": n,
                    "target_type": "log",
                    "feature_columns": feature_cols,
                    "parameters": params,
                    "metrics": metrics
                },
                MODEL_DIR / filename
            )

            print("New best model saved.")

        # Save intermediate results
        pd.DataFrame(results).to_csv(
            METRIC_DIR / "tuning_results.csv",
            index=False
        )


# 7. Final results
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("mae")

results_df.to_csv(
    METRIC_DIR / "tuning_results.csv",
    index=False
)

print("\n--- TOP 10 TUNED MODELS ---")

print(
    results_df[
        [
            "model",
            "pca_components",
            "trial",
            "mae",
            "rmse",
            "mape",
            "r2"
        ]
    ].head(10).to_string(index=False)
)

print("\n--- BEST MODEL PER CONFIGURATION ---")

best_per_config = (
    results_df
    .groupby(["model", "pca_components"])
    .head(1)
    .sort_values("mae")
)

print(
    best_per_config[
        [
            "model",
            "pca_components",
            "trial",
            "mae",
            "rmse",
            "mape",
            "r2",
            "image_mae",
            "image_mape"
        ]
    ].to_string(index=False)
)

print("\n--- BEST OVERALL TUNED MODEL ---")
print(results_df.iloc[0].to_string())

print(
    "\nTotal execution time:",
    round((time.time() - total_start) / 60, 2),
    "minutes"
)

print("\nHyperparameter tuning completed.")