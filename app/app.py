"""
FireWatch-AI — test interface for the 3 models.

Choose a model in the sidebar and test it:
    - CNN            : Sentinel-2 image -> fire / no fire
    - VLM            : ground-level photo -> wind speed and humidity
    - Decision Tree  : fire_probability, wind_speed_kmh, humidity_percent -> alert level

Run from the project root:
    streamlit run app/app.py
"""

import random
import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Each module is imported from its own folder, without changing its code
for folder in ("cnn", "vlm/src", "decision_tree"):
    path = str(ROOT / folder)
    if path not in sys.path:
        sys.path.insert(0, path)

CNN_MODELS = {
    "EfficientNet-B0 (best)": ROOT / "cnn" / "models" / "best_efficientnet_b0.pt",
    "Baseline CNN": ROOT / "cnn" / "models" / "best_baseline.pt",
}
# Test chips of the California Sentinel-2 Active-Fire dataset (CC BY 4.0),
# from fires never seen during training
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
EXAMPLES = {
    "Example: large fire": EXAMPLES_DIR / "fire_large_windy_2021-09-25.png",
    "Example: small fire": EXAMPLES_DIR / "fire_small_hopkins_2020-09-29.png",
    "Example: no fire": EXAMPLES_DIR / "no_fire_caldwell_2020-08-15.png",
}
TEST_DIR = ROOT / "cnn" / "data" / "test"
# Ground-level photos analysed by the VLM (downloaded with app/download_ground_photos.py,
# not on GitHub: the Kaggle licence of these photos is unknown)
GROUND_DIR = ROOT / "vlm" / "data" / "analysed"
VLM_CACHE_CSV = ROOT / "vlm" / "outputs" / "vlm_predictions.csv"
# One example per (wind, humidity) combination produced by the VLM
EXAMPLE_COMBINATIONS = [("Low", "High"), ("Medium", "Medium"), ("High", "Low"), ("Low", "Low")]

LEVEL_COLORS = {"faible": "#2e7d32", "modéré": "#f9a825", "élevé": "#ef6c00", "critique": "#c62828"}


st.set_page_config(page_title="FireWatch-AI", page_icon="🔥", layout="centered")


# --------------------------------------------------------------------------- #
# Model loaders (cached: each model is loaded only once)
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_cnn():
    from src.predict import detect_fire
    return detect_fire


@st.cache_resource
def load_vlm():
    import vlm_module
    return vlm_module


@st.cache_resource
def load_tree():
    import pipeline
    pipeline.load_tree()          # loads the tree once
    return pipeline


def show_error(module: str, error: Exception) -> None:
    st.error(f"The {module} model could not be loaded or run.")
    st.caption(f"{type(error).__name__}: {error}")


# --------------------------------------------------------------------------- #
# 1. CNN — fire / no fire
# --------------------------------------------------------------------------- #
def page_cnn() -> None:
    st.header("CNN — Fire detection")
    st.write("Input: a Sentinel-2 satellite image (false colour: SWIR2, SWIR1, NIR). "
             "Output: **fire** or **no fire**.")

    available = {name: path for name, path in CNN_MODELS.items() if path.exists()}
    if not available:
        st.warning("No trained CNN found in `cnn/models/`.")
        return
    model_name = st.selectbox("Model", list(available))

    source = st.radio("Image", ["Upload an image", "Example image", "Random test image"],
                      horizontal=True)
    just_selected = st.session_state.get("previous_source") != source
    st.session_state.previous_source = source
    image_file = None
    if source == "Upload an image":
        image_file = st.file_uploader("Sentinel-2 image", type=["jpg", "jpeg", "png"])
    elif source == "Example image":
        image_file = EXAMPLES[st.selectbox("Example", list(EXAMPLES))]
    else:
        if not TEST_DIR.exists():
            st.info("The test images are not on this computer (`cnn/data/test/`). "
                    "Use an example or upload an image.")
            return
        # A new image each time "Random test image" is selected or the button is clicked.
        # Changing the model keeps the same image, so both models can be compared on it.
        if st.button("Pick another image") or just_selected or "random_image" not in st.session_state:
            cls = random.choice(["wildfire", "nowildfire"])
            images = [p for p in (TEST_DIR / cls).iterdir()
                      if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
            st.session_state.random_image = random.choice(images)
        image_file = st.session_state.random_image
        st.caption(f"True class: **{image_file.parent.name}** · file `{image_file.name}`")

    if image_file is None:
        return

    image = Image.open(image_file).convert("RGB")
    try:
        result = load_cnn()(image_file, weights=available[model_name])
    except Exception as error:  # noqa: BLE001
        show_error("CNN", error)
        return

    left, right = st.columns([1, 1])
    left.image(image, caption="Input image", width="stretch")
    with right:
        prob = result["fire_probability"]
        if result["label"] == "wildfire":
            st.markdown("<h2 style='color:#c62828'>🔥 Fire</h2>", unsafe_allow_html=True)
        else:
            st.markdown("<h2 style='color:#2e7d32'>✅ No fire</h2>", unsafe_allow_html=True)
        st.metric("Fire probability", f"{prob * 100:.2f} %")
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(f"Model: {model_name} · threshold 50 %")


# --------------------------------------------------------------------------- #
# 2. VLM — weather from a ground-level photo
# --------------------------------------------------------------------------- #
SOURCE_TEXT = {
    "model": "LLaVA-1.5-7B, run now on the GPU",
    "cache": "precomputed answer of LLaVA-1.5-7B for this photo (one of the 1,000 analysed photos)",
    "fallback": "default value: this photo is not among the 1,000 analysed photos "
                "and LLaVA cannot run without a GPU",
}


def save_upload(uploaded) -> Path:
    """Save an uploaded file under its original name (the VLM cache matches on it)."""
    folder = Path(tempfile.gettempdir()) / "firewatch_uploads"
    folder.mkdir(exist_ok=True)
    path = folder / Path(uploaded.name).name
    path.write_bytes(uploaded.getvalue())
    return path


@st.cache_data
def ground_examples() -> dict:
    """One photo per (wind, humidity) combination, among the downloaded photos.
    Landscape photos come first; close-ups of flames (train_fire) are used only
    when no landscape photo has that answer (the case of wind High / humidity Low)."""
    import pandas as pd
    df = pd.read_csv(VLM_CACHE_CSV)
    df["close_up"] = df["image_name"].str.startswith("train_fire")
    df = df.sort_values(["close_up", "image_name"])
    examples = {}
    for wind, humidity in EXAMPLE_COMBINATIONS:
        rows = df[(df["wind_speed"] == wind) & (df["humidity"] == humidity)]
        for name in rows["image_name"]:
            if (GROUND_DIR / name).exists():
                examples[f"Example: wind {wind} · humidity {humidity}"] = GROUND_DIR / name
                break
    return examples


def choose_ground_photo(key: str):
    """Upload a ground-level photo, pick an example, or draw a random analysed photo."""
    source = st.radio("Ground-level photo", ["Upload a photo", "Example photo", "Random photo"],
                      horizontal=True, key=f"{key}_source")
    just_selected = st.session_state.get(f"{key}_previous_source") != source
    st.session_state[f"{key}_previous_source"] = source

    if source == "Upload a photo":
        uploaded = st.file_uploader("Photo of the scene (smoke plume visible)",
                                    type=["jpg", "jpeg", "png"], key=f"{key}_upload")
        return save_upload(uploaded) if uploaded else None

    photos = sorted(GROUND_DIR.glob("*.jpg")) if GROUND_DIR.exists() else []
    if not photos:
        st.info("The 1,000 photos analysed by the VLM are not on this computer. "
                "Download them once (about 15 min) from the project root:")
        st.code("python app/download_ground_photos.py", language="bash")
        return None

    if source == "Example photo":
        examples = ground_examples()
        if not examples:
            st.info("No example photo found among the downloaded photos.")
            return None
        return examples[st.selectbox("Example", list(examples), key=f"{key}_example")]

    # Random photo: a new one each time the mode is selected or the button is clicked
    if (st.button("Pick another photo", key=f"{key}_another") or just_selected
            or f"{key}_random" not in st.session_state):
        st.session_state[f"{key}_random"] = random.choice(photos)
    photo = st.session_state[f"{key}_random"]
    st.caption(f"Photo `{photo.name}` (one of the {len(photos)} analysed photos)")
    return photo


def page_vlm() -> None:
    st.header("VLM — Weather from a ground photo")
    st.write("Input: a **ground-level photo** of the scene, with the smoke plume visible "
             "(not a satellite image). Output: the **wind speed** and the **air humidity** "
             "(Low / Medium / High), estimated by LLaVA-1.5-7B.")

    try:
        vlm = load_vlm()
    except Exception as error:  # noqa: BLE001
        show_error("VLM", error)
        return
    gpu = vlm.model_available()
    if not gpu:
        st.info("No GPU on this computer: LLaVA-1.5-7B (14 GB) cannot run here. The interface "
                "shows the answers precomputed on a GPU for the 1,000 analysed photos; "
                "any other photo gets the default value (Medium / Medium).")

    photo = choose_ground_photo("vlm")
    if photo is None:
        return

    result = vlm.estimate_weather(str(photo), cache_csv=str(VLM_CACHE_CSV), allow_model=gpu)
    numeric = vlm.weather_to_numeric(result)

    left, right = st.columns([1, 1])
    left.image(Image.open(photo).convert("RGB"), caption="Ground-level photo", width="stretch")
    with right:
        st.metric("Wind speed", result["wind_speed"], f"{numeric['wind_kmh']} km/h", delta_color="off")
        st.metric("Air humidity", result["humidity"], f"{numeric['humidity_pct']} %", delta_color="off")
        source_note = SOURCE_TEXT.get(result["source"], result["source"])
        if result["fallback"]:
            st.warning(f"Source: {source_note}.")
        else:
            st.caption(f"Source: {source_note}.")
        st.caption("The km/h and % values are the team's conventions for each level, "
                   "not measurements.")


# --------------------------------------------------------------------------- #
# 3. Decision Tree — alert level
# --------------------------------------------------------------------------- #
def show_alert(decision: dict) -> None:
    level = decision["niveau"]
    color = LEVEL_COLORS.get(level, "#555")
    st.markdown(
        f"<div style='background:{color};color:white;padding:18px;border-radius:10px;"
        f"text-align:center;font-size:28px;font-weight:700'>Alert level: {level.upper()}</div>",
        unsafe_allow_html=True)
    st.write("")
    st.info(decision["action"])


def page_tree() -> None:
    st.header("Decision Tree — Alert level")
    st.write("Input: the fire probability, the wind speed and the air humidity. "
             "Output: the **alert level** and the action to take.")

    try:
        pipeline = load_tree()
    except Exception as error:  # noqa: BLE001
        show_error("Decision Tree", error)
        return

    c1, c2, c3 = st.columns(3)
    fire_prob = c1.slider("fire_probability", 0.0, 1.0, 0.95, 0.01)
    wind = c2.slider("wind_speed_kmh", 0, 60, 25)
    humidity = c3.slider("humidity_percent", 10, 95, 50)

    try:
        decision = pipeline.decide_alert(fire_prob, wind, humidity)
    except Exception as error:  # noqa: BLE001
        show_error("Decision Tree", error)
        return
    show_alert(decision)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
st.sidebar.title("🔥 FireWatch-AI")
choice = st.sidebar.radio("Choose the model",
                          ["CNN — Fire detection", "VLM — Weather from a photo", "Decision Tree — Alert level"])
st.sidebar.divider()
st.sidebar.caption("CNN: OUALI Ahmed Yacine\n\nVLM: TOUDJI Yousra\n\nDecision Tree: BOUNOUA Serine")

if choice.startswith("CNN"):
    page_cnn()
elif choice.startswith("VLM"):
    page_vlm()
else:
    page_tree()
