import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

columns = [
    "property_id",
    "location",
    "price",
    "title",
    "bedrooms",
    "bathrooms",
    "interior_area",
    "exterior_area",
    "attributes"
]

df = pd.read_csv(
    BASE_DIR / "data/raw/properties.csv",
    header=None,
    names=columns,
    encoding="utf-8"
)

original_count = len(df)

# 1. Remove duplicates
df = df.drop_duplicates().copy()

# 2. Convert price to numerical format
df["price"] = pd.to_numeric(
    df["price"].str.replace(r"[€,\s]", "", regex=True),
    errors="coerce"
)

df = df[df["price"] > 0].copy()

# 3. Extract and normalize property type
df["property_type"] = (
    df["title"]
    .str.replace(r"^\d+\s+Bedrooms?\s+", "", regex=True)
    .str.replace(r"^\d+\s+", "", regex=True)
    .str.strip()
)

# 4. Keep residential properties
residential_types = [
    "Apartment",
    "Detached Villa",
    "Penthouse",
    "Town House",
    "Detached",
    "Finca",
    "Semi-detached",
    "Ground Flat",
    "Duplex",
    "Studio",
    "Bungalow",
    "Sheltered Housing",
    "House",
    "Cave House"
]

df = df[df["property_type"].isin(residential_types)].copy()

# 5. Convert numerical features
numeric_columns = [
    "bedrooms",
    "bathrooms",
    "interior_area",
    "exterior_area"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 6. Extract bedroom count from title
title_bedrooms = pd.to_numeric(
    df["title"].str.extract(
        r"^(\d+)\s+Bedrooms?\b"
    )[0],
    errors="coerce"
)

df["bedrooms"] = title_bedrooms.combine_first(
    df["bedrooms"]
)

# 7. Mark suspicious numerical values
df.loc[
    ~df["bedrooms"].between(0, 50),
    "bedrooms"
] = np.nan

df.loc[
    ~df["bathrooms"].between(0, 50),
    "bathrooms"
] = np.nan

df.loc[
    df["interior_area"] <= 0,
    "interior_area"
] = np.nan

df.loc[
    df["exterior_area"] < 0,
    "exterior_area"
] = np.nan

# 8. Normalize text
df["location"] = df["location"].str.strip()

df["attributes_missing"] = (
    df["attributes"].isna().astype(int)
)

df["attributes"] = df["attributes"].fillna("")

# 9. Save cleaned dataset
output_path = BASE_DIR / "data/processed/cleaned_properties.csv"

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False, encoding="utf-8")

# 10. Summary
print("\n--- CLEANING SUMMARY ---")
print("Original records:", original_count)
print("Cleaned records:", len(df))
print("Removed records:", original_count - len(df))

print("\n--- PROPERTY TYPES ---")
print(df["property_type"].value_counts())

print("\n--- MISSING VALUES (%) ---")
print((df.isna().mean() * 100).round(2))

print("\n--- NUMERICAL STATISTICS ---")
print(df[numeric_columns + ["price"]].describe().round(2))

print("\nCleaned dataset saved successfully.")