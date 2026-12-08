import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.base import clone
from sklearn.metrics import mean_pinball_loss

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
METRIC_DIR = BASE_DIR / "outputs/metrics"

N_COMPONENTS = 32

# 1. Load datasets
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")

# 2. Load best trained model
artifact = joblib.load(
    MODEL_DIR / "tuned_lightgbm_pca32_log.joblib"
)

feature_cols = artifact["feature_columns"]


# 3. Combine tabular and image features
def combine_features(df, split):

    df = df.reset_index(drop=True).copy()

    pca = pd.read_csv(
        DATA_DIR /
        f"image_pca_{N_COMPONENTS}_{split}.csv"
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


train_data = combine_features(train, "train")
val_data = combine_features(val, "validation")

X_train = train_data[feature_cols]
X_val = val_data[feature_cols]

y_train = train_data["price"].to_numpy()
y_val = val_data["price"].to_numpy()

target = np.log1p(y_train)

# 4. Train quantile models
quantile_models = {}

for quantile in [0.10, 0.90]:

    print(f"\nTraining quantile model: {quantile}")

    pipeline = clone(artifact["pipeline"])

    pipeline.set_params(
        model__objective="quantile",
        model__alpha=quantile
    )

    pipeline.fit(X_train, target)

    quantile_models[quantile] = pipeline

    print("Training completed.")


# 5. Generate predictions
point_predictions = np.maximum(
    np.expm1(
        artifact["pipeline"].predict(X_val)
    ),
    0
)

lower_raw = np.maximum(
    np.expm1(
        quantile_models[0.10].predict(X_val)
    ),
    0
)

upper_raw = np.maximum(
    np.expm1(
        quantile_models[0.90].predict(X_val)
    ),
    0
)

# 6. Check and correct quantile crossing
crossing_rate = np.mean(
    lower_raw > upper_raw
) * 100

lower = np.minimum(lower_raw, upper_raw)
upper = np.maximum(lower_raw, upper_raw)

# 7. Evaluate prediction intervals
inside_interval = (
    (y_val >= lower) &
    (y_val <= upper)
)

coverage = np.mean(inside_interval) * 100

interval_width = upper - lower

mean_width = np.mean(interval_width)
median_width = np.median(interval_width)

below_interval = np.mean(
    y_val < lower
) * 100

above_interval = np.mean(
    y_val > upper
) * 100

lower_loss = mean_pinball_loss(
    y_val,
    lower_raw,
    alpha=0.10
)

upper_loss = mean_pinball_loss(
    y_val,
    upper_raw,
    alpha=0.90
)

# 8. Print evaluation results
print("\n--- QUANTILE REGRESSION RESULTS ---")

print("Target coverage: 80%")
print(f"Actual coverage: {coverage:.2f}%")

print(f"Below interval: {below_interval:.2f}%")
print(f"Above interval: {above_interval:.2f}%")

print(f"Mean interval width: €{mean_width:,.2f}")
print(f"Median interval width: €{median_width:,.2f}")

print(f"Quantile crossing rate: {crossing_rate:.2f}%")

print(f"Lower pinball loss: {lower_loss:,.2f}")
print(f"Upper pinball loss: {upper_loss:,.2f}")

# 9. Save predictions
predictions_df = pd.DataFrame({
    "property_id": val_data["property_id"],
    "actual_price": y_val,
    "predicted_price": point_predictions,
    "lower_price": lower,
    "upper_price": upper,
    "inside_interval": inside_interval
})

predictions_df.to_csv(
    METRIC_DIR / "quantile_predictions.csv",
    index=False
)

# 10. Save metrics
metrics = {
    "target_coverage": 80,
    "actual_coverage": coverage,
    "mean_interval_width": mean_width,
    "median_interval_width": median_width,
    "below_interval": below_interval,
    "above_interval": above_interval,
    "crossing_rate": crossing_rate,
    "lower_pinball_loss": lower_loss,
    "upper_pinball_loss": upper_loss
}

pd.DataFrame([metrics]).to_csv(
    METRIC_DIR / "quantile_metrics.csv",
    index=False
)

# 11. Save quantile models
joblib.dump(
    {
        "lower_model": quantile_models[0.10],
        "upper_model": quantile_models[0.90],
        "feature_columns": feature_cols,
        "pca_components": N_COMPONENTS,
        "target_type": "log",
        "quantiles": [0.10, 0.90]
    },
    MODEL_DIR / "quantile_lightgbm_pca32.joblib"
)

# 12. Show prediction examples
print("\n--- EXAMPLE PREDICTIONS ---")

print(
    predictions_df.head(10).to_string(index=False)
)

print("\nQuantile regression completed.")