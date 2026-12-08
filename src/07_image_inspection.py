from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = BASE_DIR / "data/raw"

extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    path for path in IMAGE_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in extensions
]

print("\n--- TOTAL IMAGES ---")
print(len(images))

print("\n--- IMAGE FORMATS ---")
print(Counter(p.suffix.lower() for p in images))

print("\n--- FIRST 20 IMAGE PATHS ---")
for path in images[:20]:
    print(path.relative_to(IMAGE_DIR))

print("\n--- UNIQUE PARENT FOLDERS ---")
print(len(set(p.parent for p in images)))

print("\n--- GPU CHECK ---")

import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))