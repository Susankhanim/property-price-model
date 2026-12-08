import pandas as pd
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

# Remove duplicate records
df = df.drop_duplicates().copy()

# Convert price to numerical value
df["price"] = pd.to_numeric(
    df["price"].str.replace(r"[€,\s]", "", regex=True),
    errors="coerce"
)

# Extract property type from title
df["property_type"] = df["title"].str.replace(
    r"^\d+\s+Bedrooms?\s+", "", regex=True
).str.strip()

print("\n--- TOTAL RECORDS ---")
print(len(df))

print("\n--- PROPERTY TYPES ---")
print(df["property_type"].value_counts().to_string())

print("\n--- PRICE STATISTICS ---")
print(df["price"].describe().round(2))

print("\n--- INVALID PRICES ---")
print(df["price"].isna().sum())

print("\n--- TOP 15 LOCATIONS ---")
print(df["location"].value_counts().head(15))

print("\n--- MISSING VALUES (%) ---")
print((df.isna().mean() * 100).round(2))


import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

FIG_DIR = BASE_DIR / "outputs/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Price distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["price"], bins=60)
plt.title("Property Price Distribution")
plt.xlabel("Price (EUR)")
plt.tight_layout()
plt.savefig(FIG_DIR / "price_distribution.png")
plt.close()

# 2. Log price distribution
plt.figure(figsize=(10, 5))
sns.histplot(np.log1p(df["price"]), bins=60)
plt.title("Log Price Distribution")
plt.xlabel("Log Price")
plt.tight_layout()
plt.savefig(FIG_DIR / "log_price_distribution.png")
plt.close()

# 3. Missing values
missing = df.isna().mean() * 100
missing = missing[missing > 0].sort_values()

plt.figure(figsize=(10, 5))
missing.plot(kind="barh")
plt.title("Missing Values by Feature")
plt.xlabel("Missing Values (%)")
plt.tight_layout()
plt.savefig(FIG_DIR / "missing_values.png")
plt.close()

# 4. Property type distribution
plt.figure(figsize=(10, 6))
df["property_type"].value_counts().head(15).sort_values().plot(
    kind="barh"
)
plt.title("Property Type Distribution")
plt.tight_layout()
plt.savefig(FIG_DIR / "property_types.png")
plt.close()

# 5. Price by location
top_locations = df["location"].value_counts().head(15).index

location_prices = (
    df[df["location"].isin(top_locations)]
    .groupby("location")["price"]
    .median()
    .sort_values()
)

plt.figure(figsize=(12, 7))
location_prices.plot(kind="barh")
plt.title("Median Property Price by Location")
plt.xlabel("Median Price (EUR)")
plt.tight_layout()
plt.savefig(FIG_DIR / "location_prices.png")
plt.close()

print("\nAll EDA figures saved successfully.")
