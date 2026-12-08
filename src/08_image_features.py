import torch
import pandas as pd
import numpy as np
import time

from pathlib import Path
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = BASE_DIR / "data/raw/images/images"

MAX_IMAGES = 5
TEST_MODE = False

# 1. Load property IDs
df = pd.read_csv(
    BASE_DIR / "data/processed/cleaned_properties.csv"
)

property_ids = df["property_id"].tolist()

if TEST_MODE:
    property_ids = property_ids[:20]

# 2. Device configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# 3. Load pretrained ResNet50
weights = ResNet50_Weights.DEFAULT

model = resnet50(weights=weights)

# Remove classification layer
model.fc = torch.nn.Identity()

model = model.to(device)
model.eval()

transform = weights.transforms()

# 4. Extract features from one property
def extract_property_features(property_id):

    folder = IMAGE_DIR / property_id

    if not folder.exists():
        return None

    images = sorted(
        folder.glob("*.jpg"),
        key=lambda p: int(p.stem.rsplit("_", 1)[-1])
    )

    if not images:
        return None

    # Select maximum 5 equally spaced images
    indices = np.linspace(
        0,
        len(images) - 1,
        min(MAX_IMAGES, len(images)),
        dtype=int
    )

    tensors = []

    for index in indices:
        try:
            with Image.open(images[index]) as image:
                image = image.convert("RGB")
                tensors.append(transform(image))

        except Exception as e:
            print("Image error:", images[index], e)

    if not tensors:
        return None

    batch = torch.stack(tensors).to(device)

    with torch.inference_mode():
        features = model(batch)

    # Mean pooling
    property_features = features.mean(dim=0)

    return property_features.cpu().numpy()
# 5. Output configuration
output_path = (
    BASE_DIR / "data/processed/image_features.csv"
)

columns = ["property_id"] + [
    f"img_{i}" for i in range(2048)
]

# 6. Resume previous extraction
processed_ids = set()

if output_path.exists():
    existing = pd.read_csv(
        output_path,
        usecols=["property_id"]
    )

    processed_ids = set(existing["property_id"])

remaining_ids = [
    pid for pid in property_ids
    if pid not in processed_ids
]

print("Already processed:", len(processed_ids))
print("Remaining properties:", len(remaining_ids))

# 7. Extract and periodically save
results = []
missing_count = 0
start = time.time()

def save_results(rows):
    if not rows:
        return

    pd.DataFrame(
        rows,
        columns=columns
    ).to_csv(
        output_path,
        mode="a",
        header=not output_path.exists(),
        index=False
    )

for property_id in tqdm(remaining_ids):

    features = extract_property_features(property_id)

    if features is not None:
        results.append([property_id, *features])
    else:
        missing_count += 1

    # Save every 100 properties
    if len(results) >= 100:
        save_results(results)
        results = []

# Save remaining results
save_results(results)

# 8. Final summary
final_df = pd.read_csv(output_path)

elapsed = time.time() - start

print("\n--- IMAGE EXTRACTION SUMMARY ---")
print("Total properties:", len(property_ids))
print("Processed properties:", len(final_df))
print("Missing properties:", missing_count)
print("Feature shape:", final_df.shape)
print("Total time:", round(elapsed / 60, 2), "minutes")