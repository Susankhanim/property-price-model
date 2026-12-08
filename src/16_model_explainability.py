import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
METRIC_DIR = BASE_DIR / "outputs/metrics"
FIGURE_DIR = BASE_DIR / "outputs/figures"

# 1. Load final multimodal model
artifact = joblib.load(
    MODEL_DIR / "tuned_lightgbm_pca32_log.joblib"
)

pipeline = artifact["pipeline"]

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

feature_cols = artifact["feature_columns"]

# 2. Load validation data
df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

pca = pd.read_csv(
    DATA_DIR / "image_pca_32_validation.csv"
)

pca = pca.set_index("property_id")

if not pca.index.is_unique:
    raise ValueError("Duplicate property IDs")

# 3. Combine tabular and image features
image_available = df["property_id"].isin(
    pca.index
).astype(int)

image_features = (
    pca.reindex(df["property_id"])
    .fillna(0)
    .reset_index(drop=True)
)

combined = pd.concat(
    [
        df,
        image_features,
        image_available.rename("image_available")
    ],
    axis=1
).copy()

# 4. Select representative sample
sample = combined.sample(
    n=min(500, len(combined)),
    random_state=42
).reset_index(drop=True)

X = sample[feature_cols]

# 5. Apply existing preprocessing
X_transformed = preprocessor.transform(X)

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = (
    preprocessor.get_feature_names_out()
)

print("Properties analysed:", len(X))
print("Transformed shape:", X_transformed.shape)

# 6. Calculate SHAP contributions
contributions = model.predict(
    X_transformed,
    pred_contrib=True
)

if hasattr(contributions, "toarray"):
    contributions = contributions.toarray()

shap_values = contributions[:, :-1]
base_values = contributions[:, -1]

assert shap_values.shape[1] == len(feature_names)

# Check SHAP additivity
raw_predictions = model.predict(
    X_transformed,
    raw_score=True
)

reconstructed = (
    base_values + shap_values.sum(axis=1)
)

assert np.allclose(
    reconstructed,
    raw_predictions,
    atol=1e-5
)

print("SHAP additivity check: PASSED")

# 7. Clean feature names
clean_names = [
    name.split("__", 1)[-1]
    for name in feature_names
]

# 8. Global feature importance
importance = pd.DataFrame({
    "feature": clean_names,
    "mean_abs_shap": np.abs(
        shap_values
    ).mean(axis=0),

    "gain_importance": model.booster_.feature_importance(
        importance_type="gain"
    )
})

importance = importance.sort_values(
    "mean_abs_shap",
    ascending=False
)

importance.to_csv(
    METRIC_DIR / "shap_feature_importance.csv",
    index=False
)

print("\n--- TOP 20 IMPORTANT FEATURES ---")

print(
    importance.head(20).to_string(index=False)
)

# 9. Plot top 20 features
top = importance.head(20).sort_values(
    "mean_abs_shap"
)

plt.figure(figsize=(10, 8))

plt.barh(
    top["feature"],
    top["mean_abs_shap"],
    color="steelblue"
)

plt.xlabel("Mean Absolute SHAP Value (Log Price)")
plt.title("SHAP Global Feature Importance")
plt.grid(axis="x", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_feature_importance.png",
    dpi=300
)

plt.close()

# 10. Group related features
def get_group(name):

    if name.startswith("pca_"):
        return "Image features"

    if name == "image_available":
        return "Image availability"

    if name.startswith("location_"):
        return "Location"

    if name.startswith("property_type_"):
        return "Property type"

    if name.startswith("attr_"):
        return "Property attributes"

    if name.endswith("_missing"):
        return "Missing indicators"

    if name in [
        "interior_area",
        "exterior_area"
    ]:
        return "Property area"

    if name in ["bedrooms", "bathrooms"]:
        return "Bedrooms and bathrooms"

    return "Other"


group_labels = np.array([
    get_group(name)
    for name in clean_names
])

group_results = []

for group in sorted(set(group_labels)):

    mask = group_labels == group

    # Sum signed SHAP values within each group
    group_contribution = shap_values[:, mask].sum(
        axis=1
    )

    group_results.append({
        "feature_group": group,
        "feature_count": int(mask.sum()),
        "mean_abs_shap": np.abs(
            group_contribution
        ).mean()
    })

group_df = pd.DataFrame(group_results)

group_df = group_df.sort_values(
    "mean_abs_shap",
    ascending=False
)

group_df.to_csv(
    METRIC_DIR / "shap_group_importance.csv",
    index=False
)

print("\n--- FEATURE GROUP IMPORTANCE ---")
print(group_df.to_string(index=False))

# 11. Plot grouped importance
plot_df = group_df.sort_values(
    "mean_abs_shap"
)

plt.figure(figsize=(10, 6))

plt.barh(
    plot_df["feature_group"],
    plot_df["mean_abs_shap"],
    color="teal"
)

plt.xlabel("Mean Absolute Grouped SHAP Value")
plt.title("Feature Group Importance")
plt.grid(axis="x", alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_group_importance.png",
    dpi=300
)

plt.close()

# 12. Explain one individual prediction
i = 0

local = pd.DataFrame({
    "feature": clean_names,
    "shap_value": shap_values[i]
})

local["absolute_effect"] = np.abs(
    local["shap_value"]
)

local = local.sort_values(
    "absolute_effect",
    ascending=False
)

predicted_price = max(
    np.expm1(raw_predictions[i]),
    0
)

print("\n--- INDIVIDUAL PREDICTION EXPLANATION ---")

print("Property ID:", sample.loc[i, "property_id"])
print("Actual price:", sample.loc[i, "price"])
print(f"Predicted price: €{predicted_price:,.2f}")

print(local.head(15).to_string(index=False))

local.to_csv(
    METRIC_DIR / "shap_individual_prediction.csv",
    index=False
)

# 13. Plot individual contributions
local_top = local.head(15).sort_values(
    "absolute_effect"
)

colors = [
    "seagreen" if v >= 0 else "indianred"
    for v in local_top["shap_value"]
]

plt.figure(figsize=(10, 7))

plt.barh(
    local_top["feature"],
    local_top["shap_value"],
    color=colors
)

plt.axvline(0, color="black", linewidth=1)

plt.xlabel("SHAP Contribution (Log Price)")
plt.title("Individual Property Prediction Explanation")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_individual_prediction.png",
    dpi=300
)

plt.close()

print("\nModel explainability completed.")