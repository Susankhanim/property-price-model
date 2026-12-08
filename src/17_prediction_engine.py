import pandas as pd
import numpy as np
import joblib
import torch
import json

from pathlib import Path
from functools import lru_cache
from io import BytesIO
from PIL import Image

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
IMAGE_DIR = BASE_DIR / "data/raw/images/images"

MAX_IMAGES = 5
N_COMPONENTS = 32


# 1. Load saved models
@lru_cache(maxsize=1)
def load_models():

    return {
        "price": joblib.load(
            MODEL_DIR / "tuned_lightgbm_pca32_log.joblib"
        ),

        "pca": joblib.load(
            MODEL_DIR / "image_pca_32.joblib"
        ),

        "quantile": joblib.load(
            MODEL_DIR / "quantile_lightgbm_pca32.joblib"
        ),

        "calibration": joblib.load(
            MODEL_DIR / "interval_calibration.joblib"
        )
    }


# 2. Load pretrained ResNet50
@lru_cache(maxsize=1)
def load_resnet():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)

    model.fc = torch.nn.Identity()
    model = model.to(device)
    model.eval()

    transform = weights.transforms()

    return model, transform, device


# 3. Read uploaded image
def read_image(photo):

    if isinstance(photo, Image.Image):
        return photo.convert("RGB")

    if isinstance(photo, (bytes, bytearray)):
        photo = BytesIO(photo)

    elif hasattr(photo, "getvalue"):
        photo = BytesIO(photo.getvalue())

    elif hasattr(photo, "read"):

        if hasattr(photo, "seek"):
            photo.seek(0)

        photo = BytesIO(photo.read())

    with Image.open(photo) as image:
        return image.convert("RGB")


# 4. Extract image features
def extract_image_features(photos, pca_model):

    warnings = []

    if photos is None:
        photos = []

    elif isinstance(
        photos,
        (str, Path, bytes, bytearray, Image.Image)
    ) or hasattr(photos, "read"):

        photos = [photos]

    else:
        photos = list(photos)

    if not photos:
        return np.zeros(N_COMPONENTS), 0, 0, warnings

    model, transform, device = load_resnet()

    indices = np.linspace(
        0,
        len(photos) - 1,
        min(MAX_IMAGES, len(photos)),
        dtype=int
    )

    tensors = []

    for index in indices:

        try:
            image = read_image(photos[index])
            tensors.append(transform(image))

        except Exception as e:

            warnings.append(
                f"Photo {index + 1} could not be read: {e}"
            )

    if not tensors:
        return np.zeros(N_COMPONENTS), 0, 0, warnings

    batch = torch.stack(tensors).to(device)

    with torch.inference_mode():

        features = model(batch)

        # Mean pooling
        features = features.mean(dim=0)

    features = (
        features.cpu().numpy().reshape(1, -1)
    )

    # Apply existing PCA
    reduced = pca_model.transform(features)[0]

    return reduced, 1, len(tensors), warnings


# 5. Clean numeric input
def clean_numeric(
    value,
    minimum=0,
    maximum=None,
    strictly_positive=False
):

    if value is None or pd.isna(value):
        return np.nan

    if isinstance(value, str) and not value.strip():
        return np.nan

    try:
        value = float(value)
    except (ValueError, TypeError):
        return np.nan

    if not np.isfinite(value):
        return np.nan

    if value < minimum:
        return np.nan

    if strictly_positive and value <= 0:
        return np.nan

    if maximum is not None and value > maximum:
        return np.nan

    return value


# 6. Normalize attributes
def normalize_attributes(attributes):

    if attributes is None:
        return set()

    if isinstance(attributes, str):
        attributes = attributes.split("|")

    return {
        str(attribute).strip().lower()
        for attribute in attributes
        if attribute is not None
        and str(attribute).strip()
    }


# 7. Prepare user input
def prepare_input(
    location,
    property_type,
    bedrooms,
    bathrooms,
    interior_area,
    exterior_area,
    attributes=None,
    photos=None
):

    models = load_models()

    feature_cols = models["price"]["feature_columns"]

    if not isinstance(location, str) or not location.strip():
        raise ValueError("Location is required.")

    if not isinstance(property_type, str) or not property_type.strip():
        raise ValueError("Property type is required.")

    row = {
        "location": location.strip(),

        "property_type": property_type.strip(),

        "bedrooms": clean_numeric(
            bedrooms, maximum=50
        ),

        "bathrooms": clean_numeric(
            bathrooms, maximum=50
        ),

        "interior_area": clean_numeric(
            interior_area,
            strictly_positive=True
        ),

        "exterior_area": clean_numeric(
            exterior_area
        )
    }

    # Numeric missing indicators
    for name in [
        "bedrooms",
        "bathrooms",
        "interior_area",
        "exterior_area"
    ]:

        row[f"{name}_missing"] = int(
            pd.isna(row[name])
        )

    row["attributes_missing"] = int(
        attributes is None
    )

    selected_attributes = normalize_attributes(
        attributes
    )

    # Attribute encoding
    for col in feature_cols:

        if col.startswith("attr_"):

            attribute_name = col[5:]

            row[col] = int(
                attribute_name in selected_attributes
            )

    # Image feature extraction
    image_features, image_available, images_used, warnings = (
        extract_image_features(
            photos,
            models["pca"]
        )
    )

    row["image_available"] = image_available

    for i in range(N_COMPONENTS):

        row[f"pca_{i}"] = float(
            image_features[i]
        )

    # Verify required features
    missing_cols = [
        col for col in feature_cols
        if col not in row
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required features: {missing_cols}"
        )

    # Match training column order
    X = pd.DataFrame([row])[feature_cols]

    # Check categorical values
    encoder = (
        models["price"]["pipeline"]
        .named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    for col, categories in zip(
        ["location", "property_type"],
        encoder.categories_
    ):

        if row[col] not in categories:

            warnings.append(
                f"Unknown training category: "
                f"{col} = {row[col]}"
            )

    return X, image_available, images_used, warnings


# 8. Generate SHAP explanation
def explain_prediction(X, pipeline, top_n=10):

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(X)

    contributions = model.predict(
        X_transformed,
        pred_contrib=True
    )

    if hasattr(contributions, "toarray"):
        contributions = contributions.toarray()

    shap_values = contributions[0, :-1]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    explanations = pd.DataFrame({

        "feature": [
            name.split("__", 1)[-1]
            for name in feature_names
        ],

        "shap_value": shap_values
    })

    explanations["absolute_effect"] = np.abs(
        explanations["shap_value"]
    )

    explanations["effect"] = np.where(
        explanations["shap_value"] >= 0,
        "increases_prediction",
        "decreases_prediction"
    )

    explanations = explanations.sort_values(
        "absolute_effect",
        ascending=False
    ).head(top_n)

    return explanations.to_dict(
        orient="records"
    )


# 9. Main prediction function
def predict_property(
    location,
    property_type,
    bedrooms,
    bathrooms,
    interior_area,
    exterior_area,
    attributes=None,
    photos=None
):

    models = load_models()

    X, image_available, images_used, warnings = (
        prepare_input(
            location=location,
            property_type=property_type,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            interior_area=interior_area,
            exterior_area=exterior_area,
            attributes=attributes,
            photos=photos
        )
    )

    # Main price prediction
    price_pipeline = models["price"]["pipeline"]

    log_prediction = price_pipeline.predict(X)[0]

    predicted_price = max(
        float(np.expm1(log_prediction)),
        0.0
    )

    # Quantile predictions
    quantile = models["quantile"]

    X_quantile = X[quantile["feature_columns"]]

    lower_prediction = (
        quantile["lower_model"]
        .predict(X_quantile)[0]
    )

    upper_prediction = (
        quantile["upper_model"]
        .predict(X_quantile)[0]
    )

    lower_raw = max(
        float(np.expm1(lower_prediction)),
        0.0
    )

    upper_raw = max(
        float(np.expm1(upper_prediction)),
        0.0
    )

    # Correct possible quantile crossing
    lower = min(lower_raw, upper_raw)
    upper = max(lower_raw, upper_raw)

    # Apply calibration
    calibration = models["calibration"]

    q_hat = calibration["q_hat"]

    calibrated_lower = max(
        float(np.expm1(
            np.log1p(lower) - q_hat
        )),
        0.0
    )

    calibrated_upper = float(
        np.expm1(
            np.log1p(upper) + q_hat
        )
    )

    # SHAP explanation
    explanations = explain_prediction(
        X,
        price_pipeline
    )

    return {

        "predicted_price": round(
            predicted_price, 2
        ),

        "lower_price": round(
            calibrated_lower, 2
        ),

        "upper_price": round(
            calibrated_upper, 2
        ),

        "target_coverage": float(
            calibration["target_coverage"]
        ),

        "currency": "EUR",

        "image_available": bool(
            image_available
        ),

        "images_used": images_used,

        "point_inside_interval": bool(
            calibrated_lower <= predicted_price
            <= calibrated_upper
        ),

        "explanation_space": "log_price",

        "explanation": explanations,

        "warnings": warnings
    }


# 10. TEST WITH PHOTOS
if __name__ == "__main__":

    photos = [
        IMAGE_DIR / "R111747/R111747_0.jpg",
        IMAGE_DIR / "R111747/R111747_1.jpg",
        IMAGE_DIR / "R111747/R111747_2.jpg"
    ]

    print("\n--- PHOTO CHECK ---")

    for photo in photos:

        print(
            photo.name,
            "| Exists:",
            photo.exists()
        )

        if not photo.is_file():
            raise FileNotFoundError(photo)

    result = predict_property(

        location="Marbella, Costa del Sol",

        property_type="Apartment",

        bedrooms=3,

        bathrooms=2,

        interior_area=150,

        exterior_area=30,

        attributes=[
            "sea views",
            "air conditioning",
            "private terrace",
            "fully fitted kitchen",
            "luxury"
        ],

        photos=photos
    )

    print("\n--- PROPERTY PREDICTION WITH IMAGES ---")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    assert result["image_available"] is True
    assert result["images_used"] == 3

    print("\nPhoto prediction test: PASSED")