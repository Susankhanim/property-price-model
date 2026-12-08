import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"

df = pd.read_csv(DATA_DIR / "cleaned_properties.csv")

# 1. Prepare attributes
def parse_attributes(value):
    if pd.isna(value):
        return []

    return sorted({
        item.strip().lower()
        for item in value.split("|")
        if item.strip()
    })

df["attributes"] = df["attributes"].apply(parse_attributes)

# 2. Add missing value indicators
numeric_columns = [
    "bedrooms",
    "bathrooms",
    "interior_area",
    "exterior_area"
]

for col in numeric_columns:
    df[f"{col}_missing"] = df[col].isna().astype(int)

# 3. Split dataset
train, temp = train_test_split(
    df,
    test_size=0.30,
    random_state=42
)

val, test = train_test_split(
    temp,
    test_size=0.50,
    random_state=42
)

# 4. Count attributes using training data only
attribute_counts = Counter(
    attribute
    for attributes in train["attributes"]
    for attribute in attributes
)

# Keep attributes appearing in at least 1% of training data
selected_attributes = sorted([
    attribute
    for attribute, count in attribute_counts.items()
    if count >= len(train) * 0.01
])

# 5. Multi-Hot Encoding
mlb = MultiLabelBinarizer(
    classes=selected_attributes
)

mlb.fit(train["attributes"])

selected_set = set(selected_attributes)

def encode_attributes(data):
    data = data.copy()

    filtered = data["attributes"].apply(
        lambda values: [
            v for v in values if v in selected_set
        ]
    )

    encoded = mlb.transform(filtered)

    encoded_df = pd.DataFrame(
        encoded,
        columns=[
            f"attr_{name}" for name in mlb.classes_
        ],
        index=data.index
    )

    data = pd.concat([data, encoded_df], axis=1)

    data["log_price"] = np.log1p(data["price"])

    return data.drop(columns=["title", "attributes"])

# 6. Transform each dataset
train = encode_attributes(train)
val = encode_attributes(val)
test = encode_attributes(test)

# 7. Save datasets
train.to_csv(DATA_DIR / "train.csv", index=False)
val.to_csv(DATA_DIR / "validation.csv", index=False)
test.to_csv(DATA_DIR / "test.csv", index=False)

# 8. Save encoder for future predictions
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    mlb,
    MODEL_DIR / "attribute_encoder.joblib"
)

# 9. Summary
print("\n--- DATA SPLIT ---")
print("Training:", train.shape)
print("Validation:", val.shape)
print("Testing:", test.shape)

print("\n--- ATTRIBUTE SELECTION ---")
print("Original attributes:", len(attribute_counts))
print("Selected attributes:", len(selected_attributes))

print("\n--- DATA LEAKAGE CHECK ---")
print("Train-Val overlap:", len(
    set(train["property_id"]) & set(val["property_id"])
))
print("Train-Test overlap:", len(
    set(train["property_id"]) & set(test["property_id"])
))
print("Val-Test overlap:", len(
    set(val["property_id"]) & set(test["property_id"])
))

print("\nDatasets and encoder saved successfully.")