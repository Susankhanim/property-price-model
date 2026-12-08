import pandas as pd
import numpy as np
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
METRIC_DIR = BASE_DIR / "outputs/metrics"

TARGET_COVERAGE = 0.80

# 1. Load validation predictions
df = pd.read_csv(
    METRIC_DIR / "quantile_predictions.csv"
)

y = df["actual_price"].to_numpy()
lower = df["lower_price"].to_numpy()
upper = df["upper_price"].to_numpy()

# 2. Convert to log-price space
y_log = np.log1p(y)
lower_log = np.log1p(lower)
upper_log = np.log1p(upper)

# 3. Calculate nonconformity scores
scores = np.maximum(
    lower_log - y_log,
    y_log - upper_log
)

# 4. Calculate calibration adjustment
n = len(scores)

rank = int(
    np.ceil((n + 1) * TARGET_COVERAGE)
)

q_hat = max(
    0.0,
    float(np.sort(scores)[rank - 1])
)

print(f"Calibration samples: {n}")
print(f"Calibration adjustment: {q_hat:.6f}")

# 5. Calibrate prediction intervals
calibrated_lower = np.maximum(
    np.expm1(lower_log - q_hat),
    0
)

calibrated_upper = np.expm1(
    upper_log + q_hat
)

# 6. Evaluate calibrated intervals
def evaluate_intervals(y, lower, upper):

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

        "mean_width": np.mean(
            upper - lower
        ),

        "median_width": np.median(
            upper - lower
        )
    }

before = evaluate_intervals(
    y, lower, upper
)

after = evaluate_intervals(
    y,
    calibrated_lower,
    calibrated_upper
)

# 7. Compare results
comparison = pd.DataFrame([
    {"method": "Original quantile", **before},
    {"method": "Calibrated quantile", **after}
])

print("\n--- CALIBRATION COMPARISON ---")
print(comparison.to_string(index=False))

# 8. Save calibrated predictions
df["calibrated_lower"] = calibrated_lower
df["calibrated_upper"] = calibrated_upper

df["inside_calibrated_interval"] = (
    (y >= calibrated_lower) &
    (y <= calibrated_upper)
)

df.to_csv(
    METRIC_DIR / "calibrated_predictions.csv",
    index=False
)

comparison.to_csv(
    METRIC_DIR / "calibration_comparison.csv",
    index=False
)

# 9. Save calibration parameters
joblib.dump(
    {
        "q_hat": q_hat,
        "target_coverage": TARGET_COVERAGE,
        "calibration_space": "log1p"
    },
    MODEL_DIR / "interval_calibration.joblib"
)

print("\n--- CALIBRATED EXAMPLES ---")

print(
    df[[
        "property_id",
        "actual_price",
        "predicted_price",
        "calibrated_lower",
        "calibrated_upper",
        "inside_calibrated_interval"
    ]].head(10).to_string(index=False)
)

print("\nInterval calibration completed.")