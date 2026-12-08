import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "properties.csv"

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
    DATA_PATH,
    header=None,
    names=columns
)

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- FIRST 5 ROWS ---")
print(df.head().to_string())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATES ---")
print(df.duplicated().sum())

print("\n--- UNIQUE PROPERTY IDS ---")
print(df["property_id"].nunique())

print("\n--- PRICE EXAMPLES ---")
print(df["price"].sample(15, random_state=42))

print("\n--- PROPERTY TITLE EXAMPLES ---")
print(df["title"].sample(20, random_state=42))

print("\n--- INVALID BEDROOMS ---")
print(df[df["bedrooms"] > 20][
    ["property_id", "title", "bedrooms", "price"]
].to_string(index=False))

print("\n--- INVALID BATHROOMS ---")
print(df[df["bathrooms"] > 20][
    ["property_id", "title", "bathrooms", "price"]
].to_string(index=False))