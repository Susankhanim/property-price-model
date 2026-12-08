import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
    median_absolute_error
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
METRIC_DIR = BASE_DIR / "outputs/metrics"
FIGURE_DIR = BASE_DIR / "outputs/figures"

# 1. Load independent test dataset
test = pd.read_csv(DATA_DIR / "test.csv")

print("Total test properties:", len(test))

# 2. Combine tabular and image features
def combine_features(df, n):

    df = df.reset_index(drop=True).copy()

    if n == 0:
        return df

    pca = pd.read_csv(
        DATA_DIR / f"image_pca_{n}_test.csv"
    )

    pca = pca.set_index("property_id")

    if not pca.index.is_unique:
        raise ValueError("Duplicate property IDs")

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


# 3. Evaluation metrics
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
        ),
        "median_ae": median_absolute_error(
            y_true, predictions
        )
    }


# 4. Identify test properties with images
image_ids = set(
    pd.read_csv(
        DATA_DIR / "image_pca_32_test.csv",
        usecols=["property_id"]
    )["property_id"]
)

image_mask = test["property_id"].isin(
    image_ids
).to_numpy()

print("Properties with images:", image_mask.sum())
print("Properties without images:", (~image_mask).sum())

# 5. Selected models
MODELS = [
    (
        "Original Tabular",
        "multimodal_lightgbm_pca0_log.joblib",
        0
    ),
    (
        "Optimized Tabular",
        "tuned_lightgbm_pca0_log.joblib",
        0
    ),
    (
        "Original Multimodal",
        "multimodal_lightgbm_pca32_log.joblib",
        32
    ),
    (
        "Final Multimodal",
        "tuned_lightgbm_pca32_log.joblib",
        32
    )
]

results = []

y_test = test["price"].to_numpy()

# 6. Evaluate saved models
for name, filename, n in MODELS:

    print(f"\n--- {name.upper()} ---")

    artifact = joblib.load(
        MODEL_DIR / filename
    )

    test_data = combine_features(test, n)

    X_test = test_data[
        artifact["feature_columns"]
    ]

    predictions = artifact["pipeline"].predict(
        X_test
    )

    if artifact["target_type"] == "log":
        predictions = np.expm1(predictions)

    predictions = np.maximum(predictions, 0)

    metrics = evaluate(
        y_test, predictions
    )

    results.append({
        "model": name,
        "subset": "All properties",
        "samples": len(y_test),
        **metrics
    })

    image_metrics = evaluate(
        y_test[image_mask],
        predictions[image_mask]
    )

    results.append({
        "model": name,
        "subset": "With images",
        "samples": int(image_mask.sum()),
        **image_metrics
    })

    missing_metrics = evaluate(
        y_test[~image_mask],
        predictions[~image_mask]
    )

    results.append({
        "model": name,
        "subset": "Without images",
        "samples": int((~image_mask).sum()),
        **missing_metrics
    })

    for metric, value in metrics.items():
        print(f"{metric.upper()}: {value:,.4f}")

    if name == "Final Multimodal":
        final_predictions = predictions
        final_X_test = X_test.copy()


# 7. Evaluate image-only model
image_artifact = joblib.load(
    MODEL_DIR /
    "image_only_ridge_pca128_log.joblib"
)

image_test = pd.read_csv(
    DATA_DIR / "image_pca_128_test.csv"
)

# Preserve the original test ordering
image_test = (
    test.loc[image_mask, ["property_id", "price"]]
    .merge(
        image_test,
        on="property_id",
        how="inner",
        validate="one_to_one"
    )
)

assert len(image_test) == image_mask.sum()

X_image = image_test[
    image_artifact["feature_columns"]
]

image_predictions = np.maximum(
    np.expm1(
        image_artifact["model"].predict(X_image)
    ),
    0
)

image_metrics = evaluate(
    image_test["price"],
    image_predictions
)

results.append({
    "model": "Image-only",
    "subset": "With images",
    "samples": len(image_test),
    **image_metrics
})

# 8. Evaluate quantile prediction intervals
quantile = joblib.load(
    MODEL_DIR / "quantile_lightgbm_pca32.joblib"
)

calibration = joblib.load(
    MODEL_DIR / "interval_calibration.joblib"
)

q_hat = calibration["q_hat"]

X_quantile = final_X_test[
    quantile["feature_columns"]
]

lower_raw = np.maximum(
    np.expm1(
        quantile["lower_model"].predict(X_quantile)
    ),
    0
)

upper_raw = np.maximum(
    np.expm1(
        quantile["upper_model"].predict(X_quantile)
    ),
    0
)

crossing_rate = np.mean(
    lower_raw > upper_raw
) * 100

lower = np.minimum(lower_raw, upper_raw)
upper = np.maximum(lower_raw, upper_raw)

# Apply validation calibration adjustment
calibrated_lower = np.maximum(
    np.expm1(
        np.log1p(lower) - q_hat
    ),
    0
)

calibrated_upper = np.expm1(
    np.log1p(upper) + q_hat
)


def evaluate_interval(y, lower, upper):

    return {
        "coverage": np.mean(
            (y >= lower) & (y <= upper)
        ) * 100,

        "below_interval": np.mean(
            y < lower
        ) * 100,

        "above_interval": np.mean(
            y > upper
        ) * 100,

        "mean_width": np.mean(upper - lower),

        "median_width": np.median(upper - lower)
    }


interval_results = pd.DataFrame([
    {
        "method": "Original quantile",
        **evaluate_interval(
            y_test, lower, upper
        )
    },
    {
        "method": "Calibrated quantile",
        **evaluate_interval(
            y_test,
            calibrated_lower,
            calibrated_upper
        )
    }
])

# 9. Save final test predictions
prediction_df = pd.DataFrame({
    "property_id": test["property_id"],
    "actual_price": y_test,
    "predicted_price": final_predictions,
    "absolute_error": np.abs(
        y_test - final_predictions
    ),
    "image_available": image_mask.astype(int),
    "original_lower": lower,
    "original_upper": upper,
    "calibrated_lower": calibrated_lower,
    "calibrated_upper": calibrated_upper,
    "inside_interval": (
        (y_test >= calibrated_lower) &
        (y_test <= calibrated_upper)
    ),
    "point_inside_interval": (
        (final_predictions >= calibrated_lower) &
        (final_predictions <= calibrated_upper)
    )
})

prediction_df.to_csv(
    METRIC_DIR / "final_test_predictions.csv",
    index=False
)

# 10. Save final metrics
results_df = pd.DataFrame(results)

results_df.to_csv(
    METRIC_DIR / "final_test_metrics.csv",
    index=False
)

interval_results.to_csv(
    METRIC_DIR / "final_test_interval_metrics.csv",
    index=False
)

# 11. Print final results
print("\n--- FINAL TEST RESULTS: ALL PROPERTIES ---")

print(
    results_df[
        results_df["subset"] == "All properties"
    ].to_string(index=False)
)

print("\n--- FAIR COMPARISON: SAME IMAGE SUBSET ---")

print(
    results_df[
        results_df["subset"] == "With images"
    ].to_string(index=False)
)

print("\n--- PROPERTIES WITHOUT IMAGES ---")

print(
    results_df[
        results_df["subset"] == "Without images"
    ].to_string(index=False)
)

print("\n--- FINAL INTERVAL EVALUATION ---")
print(interval_results.to_string(index=False))

print(f"\nQuantile crossing rate: {crossing_rate:.2f}%")

print(
    "Point predictions inside calibrated interval:",
    f"{prediction_df['point_inside_interval'].mean()*100:.2f}%"
)

# 12. Actual vs predicted price plot
plt.figure(figsize=(8, 7))

plt.scatter(
    y_test,
    np.maximum(final_predictions, 1),
    alpha=0.4,
    s=15
)

minimum = min(
    y_test.min(),
    np.maximum(final_predictions, 1).min()
)

maximum = max(
    y_test.max(),
    final_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect prediction"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Actual Price (€)")
plt.ylabel("Predicted Price (€)")
plt.title("Final Model: Actual vs Predicted Price")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "final_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# 13. Fair MAE comparison plot
comparison = results_df[
    results_df["subset"] == "With images"
].copy()

plt.figure(figsize=(10, 5))

plt.barh(
    comparison["model"],
    comparison["mae"] / 1000
)

plt.xlabel("MAE (Thousand Euros)")
plt.title("Final Test Model Comparison")
plt.grid(axis="x", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "final_model_comparison.png",
    dpi=300
)

plt.close()

# 14. Residual distribution
residuals = y_test - final_predictions

plt.figure(figsize=(9, 5))

plt.hist(
    residuals / 1000,
    bins=60,
    edgecolor="black",
    alpha=0.75
)

plt.axvline(0, color="red", linestyle="--")

plt.xlabel("Residual (Thousand Euros)")
plt.ylabel("Frequency")
plt.title("Final Model Residual Distribution")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "final_residual_distribution.png",
    dpi=300
)

plt.close()

print("\nFinal test evaluation completed.")