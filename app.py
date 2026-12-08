import html
import json
import sys
from importlib import import_module
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

# The existing prediction engine has a numeric filename.
# import_module lets us import it without renaming the tested file.
engine = import_module("17_prediction_engine")



GROUPS = [
    ("Views", ("view",)),
    ("Pool & garden", ("pool", "garden", "terrace")),
    ("Parking", ("parking", "garage")),
    ("Location", ("close", "near", "urbanisation", "town")),
    ("Condition & status", ("condition", "resale", "investment", "holiday", "luxury")),
]

st.set_page_config(page_title="Costa del Sol Property Valuation", layout="wide")


def icon(name, size=18, stroke="currentColor"):
    paths = {
        "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
        "camera": '<path d="M4 7h3l1.5-2h7L17 7h3v11H4z"/><circle cx="12" cy="12" r="3.5"/>',
        "spark": '<path d="m12 3 1.5 5.5L19 10l-5.5 1.5L12 17l-1.5-5.5L5 10l5.5-1.5z"/>',
        "pin": '<path d="M20 10c0 5-8 11-8 11S4 15 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.5"/>',
        "ruler": '<path d="m3 17 14-14 4 4L7 21H3z"/><path d="m12 8 4 4M9 11l2 2M6 14l2 2"/>',
    }
    return f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{stroke}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{paths[name]}</svg>'


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
        :root { --void:#0d0a14; --panel:#191322; --ink:#f7f4ff; --muted:#c0b7ce; --line:#40354e; --accent:#b69aff; }
        html {scroll-behavior:auto !important;}
        .stApp, [data-testid="stAppViewContainer"] {background:var(--void);color:var(--ink);font-family:Manrope, sans-serif;}
        [data-testid="stHeader"] {background:transparent; visibility:hidden;}
        [data-testid="stSidebar"], [data-testid="stToolbar"] {display:none;}
        .block-container {max-width:1600px; padding:24px 4vw 48px;}
        .brand {display:flex;align-items:center;gap:12px;color:#fff;font-size:19px;font-weight:800;letter-spacing:.22em; min-height:44px;}
        .eyebrow {color:#c8b3ff;font-size:12px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;}
        .section-head {margin:65px 0 20px;scroll-margin-top:25px;}
        .section-head h2 {color:#fff !important;font-size:clamp(26px,3vw,42px);letter-spacing:-.035em;margin:8px 0;padding:0;}
        .subhead {display:flex;align-items:center;gap:10px;font-size:16px;font-weight:700;color:#f7f4ff;margin:8px 0 12px;}
        .subhead svg {color:var(--accent);}
        [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stContainer"] {border-color:var(--line);}
        [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {color:#eee8fa !important;font-size:14px !important;font-weight:600 !important;}
        .stApp input, .stApp textarea, .stApp [data-baseweb="input"] input {color:#fff !important;-webkit-text-fill-color:#fff !important;caret-color:#fff !important;background:#21192c !important;opacity:1 !important;font-size:16px !important;}
        .stApp input::placeholder {color:#c0b7ce !important;-webkit-text-fill-color:#c0b7ce !important;opacity:1;}
        .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="select"] > div {background:#21192c !important;color:#fff !important;border-color:#554565 !important;border-radius:10px !important;min-height:47px;}
        .stApp [data-baseweb="select"] * {color:#f7f4ff !important;}
        .stApp [data-baseweb="select"] svg {fill:#d7c8f4 !important;}
        .stApp [data-testid="stNumberInput"] button {background:#32243f !important;color:#fff !important;border-color:#554565 !important;}
        .stApp [data-testid="stNumberInput"] button svg {fill:#fff !important;}
        .stApp [data-testid="stNumberInput"] button:disabled {opacity:.5;}
        [data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"], [role="option"] {background:#21192c !important;color:#fff !important;}
        [role="option"] * {color:#fff !important;} [role="option"]:hover,[role="option"][aria-selected="true"] {background:#49365f !important;}
        [data-baseweb="tag"] {background:#574078 !important;color:#fff !important;}
        .stApp [data-testid="stFileUploaderDropzone"] {background:#21192c !important;border:1px dashed #8e73b3 !important;border-radius:14px;padding:24px;min-height:130px;}
        .stApp [data-testid="stFileUploader"] p,.stApp [data-testid="stFileUploader"] small,.stApp [data-testid="stFileUploader"] span {color:#e8dff8 !important;}
        .stApp button[kind="secondary"] {background:#21192c !important;color:#fff !important;border:1px solid #645176 !important;border-radius:10px;}
        .stApp button[kind="primary"] {background:#e5d9ff !important;color:#171020 !important;border:0 !important;border-radius:12px;min-height:52px;font-weight:800;}
        .stApp button[kind="primary"] p {color:#171020 !important;font-weight:800;}
        .stApp button[kind="primary"]:hover {background:#fff !important;}
        .photo-title {color:#fff;font-size:24px;font-weight:700;margin:4px 0 12px;}
        .photo-meta,.notice {color:#c0b7ce;font-size:13px;line-height:1.6;}
        .photo-meta {display:flex;justify-content:space-between;margin:12px 0;}
        .result-card {padding:clamp(24px,5vw,64px);border:1px solid #5b4478;border-radius:22px;background:radial-gradient(ellipse at 80% 10%,#3b2458,#191322 65%);scroll-margin-top:25px;}
        .result-card h2 {color:#fff !important;font-size:clamp(42px,7vw,86px);letter-spacing:-.06em;margin:12px 0;}
        .range {color:#e5d9ff;font-size:17px;}.result-grid {display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:30px;border-top:1px solid #554565;padding-top:22px;}
        .result-stat span {display:block;color:#c0b7ce;font-size:13px;margin-bottom:8px;}.result-stat strong {color:#fff;font-size:18px;}.result-footnote {color:#c0b7ce;margin-top:24px;font-size:13px;}
        .footer-line {border-top:1px solid #40354e;margin-top:50px;padding:22px 0;color:#c0b7ce;font-size:12px;}
        @media(max-width:640px){.block-container{padding:16px 14px 32px}.result-grid{grid-template-columns:1fr}.section-head{margin-top:42px}#valuation-form{margin-top:16px}}
        .block-container {padding-top:12px;}
        [data-testid="stMain"], [data-testid="stAppViewContainer"] {overflow-x:hidden;}
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"]:first-of-type {min-height:44px;}
        #valuation-form {margin-top:18px;}
        *, *::before, *::after {animation:none !important;transition:none !important;scroll-behavior:auto !important;}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_schema():
    artifact = engine.load_models()["price"]
    encoder = (
        artifact["pipeline"].named_steps["preprocessor"]
        .named_transformers_["categorical"].named_steps["encoder"]
    )
    towns, types = encoder.categories_
    return {
        "towns": [str(value) for value in towns if pd.notna(value)],
        "types": [str(value) for value in types if pd.notna(value)],
        "features": sorted(
            col[5:] for col in artifact["feature_columns"]
            if col.startswith("attr_")
        ),
    }


def group_features(features):
    groups, rest = {name: [] for name, _ in GROUPS}, []
    for feature in features:
        for name, keys in GROUPS:
            if any(key in feature.lower() for key in keys):
                groups[name].append(feature)
                break
        else:
            rest.append(feature)
    groups["Interior & other"] = rest
    return groups


def readable(col, image_available):
    if col.startswith("attr_"):
        return col[5:].replace("_", " ").capitalize()
    if col.startswith("location_"):
        return "Location: " + col[len("location_"):]
    if col.startswith("property_type_"):
        return "Property type: " + col[len("property_type_"):]
    if col.startswith("pca_"):
        label = "Visual component" if image_available else "No-photo baseline component"
        return f"{label} {col[4:]}"
    return {
        "interior_area": "Interior area",
        "exterior_area": "Exterior area",
        "bedrooms": "Bedrooms",
        "bathrooms": "Bathrooms",
        "image_available": "Photo availability",
        "exterior_area_missing": "Exterior area missing indicator",
        "interior_area_missing": "Interior area missing indicator",
        "bedrooms_missing": "Bedrooms missing indicator",
        "bathrooms_missing": "Bathrooms missing indicator",
        "attributes_missing": "Attributes missing indicator",
    }.get(col, col.replace("_", " ").capitalize())


def safe_image(uploaded_file):
    try:
        return Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
    except Exception:
        return None


def run_prediction(town, ptype, bedrooms, bathrooms, indoor, outdoor, chosen, files):
    prediction = engine.predict_property(
        location=town,
        property_type=ptype,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        interior_area=indoor,
        exterior_area=outdoor,
        attributes=chosen,
        photos=files,
    )
    price = prediction["predicted_price"]
    has_images = prediction["image_available"]
    factors = pd.DataFrame([
        {
            "factor": readable(item["feature"], has_images),
            "effect": f'{item["shap_value"]:+.3f}',
        }
        for item in prediction["explanation"][:8]
    ], columns=["factor", "effect"])
    return {
        "price": price,
        "lo": prediction["lower_price"],
        "hi": prediction["upper_price"],
        "coverage": prediction["target_coverage"],
        "per_m2": price / indoor,
        "model": (
            f'Tuned LightGBM + ResNet50 · {prediction["images_used"]} photos used'
            if has_images else "Tuned LightGBM · no photos used"
        ),
        "factors": factors,
        "warnings": prediction["warnings"],
        "point_inside_interval": prediction["point_inside_interval"],
        "summary": {"town": town, "type": ptype, "beds": bedrooms,
                    "baths": bathrooms, "indoor": indoor},
    }


def clear_user_state():
    preserved = {"_last_reset_token", "restart_button"}
    for key in list(st.session_state.keys()):
        if key not in preserved:
            del st.session_state[key]
    st.session_state["result"] = None


def restart():
    clear_user_state()
    st.session_state["_scroll_to_form"] = True


def handle_restart_query():
    reset_token = st.query_params.get("reset")
    if reset_token and reset_token != st.session_state.get("_last_reset_token"):
        clear_user_state()
        st.session_state["_last_reset_token"] = reset_token
        st.session_state["_scroll_to_form"] = True


def scroll_parent_to(target):
    components.html(
        f"""
        <script>
          try {{
            const go = () => {{
              const target = window.parent.document.getElementById({json.dumps(target)});
              if (target) {{
                target.scrollIntoView({{ behavior: 'instant', block: 'start' }});
                window.parent.scrollTo({{ top: Math.max(0, target.offsetTop - 8), behavior: 'instant' }});
              }}
            }};
            window.requestAnimationFrame(() => window.setTimeout(go, 80));
            window.setTimeout(go, 420);
            window.setTimeout(go, 900);
          }} catch (error) {{ /* Some Streamlit hosts isolate component DOM access. */ }}
        </script>
        """,
        height=0,
        scrolling=False,
    )



def render_result(result):
    if not result:
        st.markdown('<div class="empty-results">Your valuation will resolve here once the property brief is complete.</div>', unsafe_allow_html=True)
        return
    summary = result["summary"]
    st.markdown(
        f'''<div id="valuation-result" class="result-card">
            <div class="eyebrow">Your indicative valuation</div>
            <h2>€{result["price"]:,.0f}</h2>
            <div class="range">{result["coverage"]:.0%} target prediction interval · €{result["lo"]:,.0f} — €{result["hi"]:,.0f}</div>
            <div class="result-grid">
                <div class="result-stat"><span>Property</span><strong>{html.escape(summary["type"])}</strong></div>
                <div class="result-stat"><span>Location</span><strong>{html.escape(summary["town"])}</strong></div>
                <div class="result-stat"><span>Price / m²</span><strong>€{result["per_m2"]:,.0f}</strong></div>
            </div>
            <div class="result-footnote">{html.escape(result["model"])} · based on your submitted property profile</div>
        </div>''',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-head"><h2>What shaped the estimate</h2></div>',
        unsafe_allow_html=True,
    )
    st.dataframe(result["factors"], hide_index=True, width="stretch")
    st.caption("SHAP contributions in log-price units. Positive values raise the model estimate; negative values lower it. These are not causal effects.")
    st.caption("Coverage is a target, not a guarantee for an individual property.")
    if not result["point_inside_interval"]:
        st.info("The point estimate falls outside the separately predicted interval.")
    for warning in result["warnings"]:
        st.warning(warning)


def main():
    inject_styles()
    handle_restart_query()
    schema = get_schema()

    if "result" not in st.session_state:
        st.session_state.result = None

    top_left, _, top_right = st.columns([3, 5, 1.4])
    with top_left:
        st.markdown('<div class="brand">Costa del Sol</div>', unsafe_allow_html=True)
    with top_right:
        st.button("Restart", key="restart_button", use_container_width=True, on_click=restart)

    st.markdown('<div id="valuation-form" class="section-head"><div class="eyebrow">01 / Property details</div><h2>Tell us about your property.</h2></div>', unsafe_allow_html=True)
    if st.session_state.pop("_scroll_to_form", False):
        scroll_parent_to("valuation-form")

    with st.container(border=True):
        st.markdown(f'<div class="subhead">{icon("pin")} Location & type</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            town = st.selectbox("Location", schema["towns"], index=schema["towns"].index("Marbella, Costa del Sol") if "Marbella, Costa del Sol" in schema["towns"] else 0, key="town_input")
        with c2:
            ptype = st.selectbox("Property type", schema["types"], index=schema["types"].index("Apartment") if "Apartment" in schema["types"] else 0, key="type_input")
        st.markdown(f'<div class="subhead">{icon("ruler")} Property dimensions</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            bedrooms = st.number_input("Bedrooms", 0, 20, 2, key="bedrooms_input")
        with c2:
            bathrooms = st.number_input("Bathrooms", 0, 20, 2, key="bathrooms_input")
        with c3:
            indoor = st.number_input("Interior area · m²", 15, 5000, 100, step=5, key="indoor_input")
        with c4:
            outdoor = st.number_input("Exterior area · m²", 0, 1_000_000, 0, step=10, key="outdoor_input")

    with st.container(border=True):
        st.markdown(f'<div class="subhead">{icon("spark")} Additional features</div>', unsafe_allow_html=True)
        chosen = []
        groups = [(name, items) for name, items in group_features(schema["features"]).items() if items]
        for i in range(0, len(groups), 2):
            cols = st.columns(2)
            for col, (name, items) in zip(cols, groups[i:i+2]):
                with col:
                    chosen += st.multiselect(name, items, key=f"feature_{name}")

    with st.container(border=True):
        st.markdown(f'<div class="subhead">{icon("camera")} Property photos (optional)</div>', unsafe_allow_html=True)
        limit = engine.MAX_IMAGES
        uploaded = st.file_uploader(f"Upload up to {limit} property photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="photo_uploads")
        uploaded = uploaded or []
        if len(uploaded) > limit:
            st.warning(f"Only the first {limit} photos will be used.")
        active_files = uploaded[:limit]
        st.markdown(f'<div class="photo-meta"><span>{len(active_files)} / {limit} selected</span><span>JPG · PNG · WEBP</span></div>', unsafe_allow_html=True)
        if active_files:
            cols = st.columns(min(len(active_files), 5))
            for idx, file in enumerate(active_files):
                with cols[idx % len(cols)]:
                    image = safe_image(file)
                    if image is not None:
                        st.image(image, use_container_width=True)
                    else:
                        st.warning("Invalid image")

    _, estimate_col, _ = st.columns([1, 2, 1])
    with estimate_col:
        go = st.button("Estimate property value", type="primary", use_container_width=True, key="estimate_button")

    if go:
        try:
            st.session_state.result = run_prediction(town, ptype, bedrooms, bathrooms, indoor, outdoor, chosen, active_files)
            st.session_state["_scroll_to_result"] = True
        except Exception as exc:
            st.session_state.result = None
            st.error(f"We could not complete the estimate. Please check the property details and try again. ({exc})")

    if st.session_state.result:
        st.markdown('<div class="section-head"><div class="eyebrow">02 / Your result</div><h2>Estimated property value</h2></div>', unsafe_allow_html=True)
        render_result(st.session_state.result)
        st.caption("Indicative estimate, not a formal appraisal.")
    if st.session_state.pop("_scroll_to_result", False) and st.session_state.result:
        scroll_parent_to("valuation-result")

    st.markdown('<div class="footer-line">Costa del Sol property valuation</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
