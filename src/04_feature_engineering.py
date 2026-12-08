import pandas as pd
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    BASE_DIR / "data/processed/cleaned_properties.csv"
)

# Normalize and separate attributes
df["attributes"] = df["attributes"].fillna("")

attribute_lists = df["attributes"].apply(
    lambda x: list({
        item.strip().lower()
        for item in x.split("|")
        if item.strip()
    })
)

# Count attribute frequencies
attribute_counts = Counter(
    attribute
    for attributes in attribute_lists
    for attribute in attributes
)

print("\n--- TOTAL UNIQUE ATTRIBUTES ---")
print(len(attribute_counts))

print("\n--- TOP 40 ATTRIBUTES ---")

for attribute, count in attribute_counts.most_common(40):
    percentage = count / len(df) * 100
    print(f"{attribute:40} {count:5} ({percentage:.2f}%)")

print("\n--- ATTRIBUTES PER PROPERTY ---")
print(attribute_lists.apply(len).describe().round(2))

print("\n--- NUMERICAL FEATURE STATISTICS ---")
print(df[
    ["bedrooms", "bathrooms", "interior_area", "exterior_area"]
].describe().round(2).to_string())