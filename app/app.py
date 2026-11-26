"""
FireWatch-AI — test interface for the 3 models.

Choose a model in the sidebar and test it:
    - CNN            : Sentinel-2 image -> fire / no fire
    - LSTM           : starting fire + weather -> fire spread
    - Decision Tree  : situation values -> alert level

Run from the project root:
    streamlit run app/app.py
"""

import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Each module is imported from its own folder, without changing its code
for folder in ("cnn", "lstm/src", "decision_tree"):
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
def load_lstm():
    import predict as lstm_predict
    return lstm_predict


@st.cache_resource
def load_tree():
    import joblib
    import alert_core
    return joblib.load(alert_core.TREE_PATH), alert_core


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
# 2. LSTM — fire spread
# --------------------------------------------------------------------------- #
def page_lstm() -> None:
    st.header("LSTM — Fire spread")
    st.write("Input: a starting fire and the weather. Output: how the fire spreads.")

    try:
        lstm = load_lstm()
    except Exception as error:  # noqa: BLE001
        show_error("LSTM", error)
        return
    grid = lstm.GRID

    st.subheader("Starting fire")
    c1, c2, c3 = st.columns(3)
    x = c1.slider("Position x", 0, grid - 1, grid // 2)
    y = c2.slider("Position y", 0, grid - 1, grid // 2)
    radius = c3.slider("Size (radius)", 1, grid // 4, 2)

    st.subheader("Weather")
    c1, c2, c3, c4 = st.columns(4)
    wind = c1.slider("Wind (km/h)", 0, 40, 20)
    direction = c2.selectbox("Wind blows toward", ["East", "South", "West", "North"])
    humidity = c3.slider("Humidity (%)", 0, 100, 30)
    steps = c4.slider("Steps ahead", 1, 6, 3)

    yy, xx = np.mgrid[0:grid, 0:grid]
    start = ((xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2).astype(np.float32)
    angle = {"East": 0, "South": 90, "West": 180, "North": 270}[direction]

    try:
        result = lstm.predict_spread(start, wind, angle, humidity, steps=steps)
    except Exception as error:  # noqa: BLE001
        show_error("LSTM", error)
        return

    masks = [result["start_mask"]] + list(result["masks"])
    fig, axes = plt.subplots(1, len(masks), figsize=(2.2 * len(masks), 2.4))
    for t, (ax, mask) in enumerate(zip(np.atleast_1d(axes), masks)):
        ax.imshow(mask, cmap="hot", vmin=0, vmax=1)
        ax.set_title("now" if t == 0 else f"t+{t}", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    cells = result["burning_cells"]
    total = grid * grid
    c1, c2 = st.columns(2)
    c1.metric("Burning area now", f"{cells[0] / total * 100:.1f} %")
    c2.metric(f"Burning area at t+{steps}", f"{cells[-1] / total * 100:.1f} %",
              delta=f"+{(cells[-1] - cells[0]) / total * 100:.1f} %", delta_color="inverse")


# --------------------------------------------------------------------------- #
# 3. Decision Tree — alert level
# --------------------------------------------------------------------------- #
def page_tree() -> None:
    st.header("Decision Tree — Alert level")
    st.write("Input: the situation. Output: the **alert level** and the action to take.")

    try:
        bundle, alert_core = load_tree()
    except Exception as error:  # noqa: BLE001
        show_error("Decision Tree", error)
        return

    c1, c2 = st.columns(2)
    fire_prob = c1.slider("Fire probability (CNN)", 0.0, 1.0, 0.95, 0.01)
    burning_now = c2.slider("Burning area now (%)", 0, 100, 10)
    burning_t3 = c1.slider("Burning area at t+3 (%)", 0, 100, 40)
    temperature = c2.slider("Temperature (°C)", 10, 50, 35)
    wind = c1.slider("Wind (km/h)", 0, 40, 20)
    humidity = c2.slider("Humidity (%)", 0, 100, 30)

    burning_t3 = max(burning_t3, burning_now)   # a fire does not shrink
    features = {
        "fire_probability": fire_prob,
        "burning_now": burning_now / 100,
        "burning_t3": burning_t3 / 100,
        "spread_gain": (burning_t3 - burning_now) / 100,
        "wind_speed_kmh": float(wind),
        "humidity_percent": float(humidity),
        "temperature_c": float(temperature),
    }

    try:
        import pandas as pd
        level = bundle["model"].predict(pd.DataFrame([features])[bundle["features"]])[0]
    except Exception as error:  # noqa: BLE001
        show_error("Decision Tree", error)
        return

    color = LEVEL_COLORS.get(level, "#555")
    st.markdown(
        f"<div style='background:{color};color:white;padding:18px;border-radius:10px;"
        f"text-align:center;font-size:28px;font-weight:700'>Alert level: {level.upper()}</div>",
        unsafe_allow_html=True)
    st.write("")
    st.info(alert_core.ACTIONS.get(level, ""))


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
st.sidebar.title("🔥 FireWatch-AI")
choice = st.sidebar.radio("Choose the model",
                          ["CNN — Fire detection", "LSTM — Fire spread", "Decision Tree — Alert level"])
st.sidebar.divider()
st.sidebar.caption("CNN: OUALI Ahmed Yacine\n\nLSTM: TOUDJI Yousra\n\nDecision Tree: BOUNOUA Serine")

if choice.startswith("CNN"):
    page_cnn()
elif choice.startswith("LSTM"):
    page_lstm()
else:
    page_tree()
