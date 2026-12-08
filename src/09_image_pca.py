import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
MODEL_DIR = BASE_DIR / "models"
FIGURE_DIR = BASE_DIR / "outputs/figures"
METRIC_DIR = BASE_DIR / "outputs/metrics"

COMPONENTS = [32, 64, 128]

# 1. Load image features
images = pd.read_csv(
    DATA_DIR / "image_features.csv"
)

# 2. Load existing dataset splits
train = pd.read_csv(DATA_DIR / "train.csv")
val = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# 3. Identify image feature columns
feature_cols = [
    col for col in images.columns
    if col.startswith("img_")
]

# 4. Match image features with dataset splits
def match_images(df):
    return df[["property_id"]].merge(
        images,
        on="property_id",
        how="inner",
        validate="one_to_one"
    )

train_images = match_images(train)
val_images = match_images(val)
test_images = match_images(test)

print("\n--- IMAGE COVERAGE ---")

for name, original, matched in [
    ("Train", train, train_images),
    ("Validation", val, val_images),
    ("Test", test, test_images)
]:
    print(
        f"{name}: {len(matched)}/{len(original)} "
        f"({len(matched)/len(original)*100:.2f}%)"
    )

# 5. Convert features to NumPy arrays
X_train = train_images[feature_cols].to_numpy(
    dtype=np.float32
)

X_val = val_images[feature_cols].to_numpy(
    dtype=np.float32
)

X_test = test_images[feature_cols].to_numpy(
    dtype=np.float32
)

# 6. Fit PCA using training data only
results = []

for n in COMPONENTS:

    print(f"\n--- PCA: {n} COMPONENTS ---")

    pca = PCA(
        n_components=n,
        svd_solver="randomized",
        random_state=42
    )

    train_pca = pca.fit_transform(X_train)
    val_pca = pca.transform(X_val)
    test_pca = pca.transform(X_test)

    explained_variance = (
        pca.explained_variance_ratio_.sum()
    )

    print(
        "Explained variance:",
        f"{explained_variance * 100:.2f}%"
    )

    print("Train shape:", train_pca.shape)
    print("Validation shape:", val_pca.shape)
    print("Test shape:", test_pca.shape)

    # 7. Save PCA model
    joblib.dump(
        pca,
        MODEL_DIR / f"image_pca_{n}.joblib"
    )

    # 8. Save transformed features
    columns = [
        f"pca_{i}" for i in range(n)
    ]

    for name, original, transformed in [
        ("train", train_images, train_pca),
        ("validation", val_images, val_pca),
        ("test", test_images, test_pca)
    ]:

        output = pd.DataFrame(
            transformed,
            columns=columns
        )

        output.insert(
            0,
            "property_id",
            original["property_id"].to_numpy()
        )

        output.to_csv(
            DATA_DIR / f"image_pca_{n}_{name}.csv",
            index=False
        )

    results.append({
        "components": n,
        "explained_variance": explained_variance,
        "reduction_percent": (
            1 - n / len(feature_cols)
        ) * 100
    })

# 9. Save comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    METRIC_DIR / "pca_comparison.csv",
    index=False
)

print("\n--- PCA COMPARISON ---")
print(results_df.to_string(index=False))

# 10. Plot explained variance
plt.figure(figsize=(8, 5))

plt.plot(
    results_df["components"],
    results_df["explained_variance"] * 100,
    marker="o",
    linewidth=2
)

plt.xlabel("Number of PCA Components")
plt.ylabel("Explained Variance (%)")
plt.title("PCA Explained Variance Comparison")
plt.xticks(COMPONENTS)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "pca_comparison.png",
    dpi=300
)

plt.close()

print("\nPCA completed successfully.")