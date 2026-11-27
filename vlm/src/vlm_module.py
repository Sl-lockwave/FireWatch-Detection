"""
VLM module: estimate wind speed and air humidity (Low / Medium / High)
from a ground-level photo of a wildfire scene, using LLaVA-1.5-7B (float16)
with few-shot In-Context Learning.

Usage in the pipeline:
    load_model()                                   # once
    r = estimate_weather("scene.jpg")              # {"wind_speed", "humidity", "fallback", "source"}
    # no GPU (laptop / demo): read the precomputed answer instead
    r = estimate_weather("scene.jpg", cache_csv="vlm/outputs/vlm_predictions.csv", allow_model=False)
    x = weather_to_numeric(r)                      # {"wind_kmh", "humidity_pct", "fallback"}

The outputs are visual ESTIMATES (pseudo-labels), not measurements.
The Groq/Qwen teacher experiment is intentionally not part of this module
(it was abandoned); never store API keys in code.
"""
import os
import re
import random

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
IMG_SIZE = 512
DEFAULT_LEVEL = "Medium"      # used only when an answer cannot be parsed
SEED = 42

# ---------------------------------------------------------------- prompt
PREFIX = '{"wind_speed": "'
PROMPT = (
    "USER: <image>\n"
    "You are a wildfire meteorologist. You always answer, even when unsure: "
    "give your best visual estimate of the wind speed and the air humidity "
    "from the smoke plume and the scene.\n"
    "Examples:\n"
    'Example 1: Thick, dark smoke rising straight up -> {"wind_speed": "Low", "humidity": "High"}\n'
    'Example 2: Smoke spreading horizontally and fast -> {"wind_speed": "High", "humidity": "Low"}\n'
    'Example 3: Moderate smoke, slightly tilted -> {"wind_speed": "Medium", "humidity": "Medium"}\n'
    'Example 4: Strongly tilted smoke over wet, green forest -> {"wind_speed": "High", "humidity": "High"}\n'
    'Example 5: Thin smoke rising straight up over dry, dusty ground -> {"wind_speed": "Low", "humidity": "Low"}\n'
    "Now answer for THIS image with ONLY a JSON object in the same format.\n"
    "ASSISTANT: " + PREFIX
)

# ---------------------------------------------------------------- mapping
# Conventions chosen by the team, NOT measurements.

LEVEL_TO_WIND_KMH = {"Low": 10, "Medium": 25, "High": 45}
LEVEL_TO_HUMIDITY_PCT = {"Low": 25, "Medium": 50, "High": 80}

_W_RE = re.compile(r'wind\\?_speed"\s*:\s*"(Low|Medium|High)', re.I)
_H_RE = re.compile(r'humidity"\s*:\s*"(Low|Medium|High)', re.I)

_state = {}


# ---------------------------------------------------------------- parsing
def extract(text):
    """Return (wind, humidity) as 'Low'/'Medium'/'High', or None if missing."""
    w = _W_RE.search(text)
    h = _H_RE.search(text)
    return (w.group(1).capitalize() if w else None,
            h.group(1).capitalize() if h else None)


# ---------------------------------------------------------------- model
def load_model(model_id=MODEL_ID):
    """Load LLaVA once (float16, ~14 GB, fits a 16 GB T4). Safe to call twice."""
    if "model" in _state:
        return
    import torch
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    _state["processor"] = AutoProcessor.from_pretrained(model_id)
    _state["model"] = LlavaForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, device_map="auto")


def model_available():
    """True if a GPU is present, i.e. LLaVA-1.5-7B (float16, ~14 GB) can run."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _lookup(image_path, cache_csv):
    """Read a precomputed answer from the results CSV (matched on file name)."""
    import pandas as pd
    df = pd.read_csv(cache_csv).set_index("image_name")
    name = os.path.basename(image_path)
    if name not in df.index:
        return None
    w, h = df.loc[name, "wind_speed"], df.loc[name, "humidity"]
    if w not in LEVEL_TO_WIND_KMH or h not in LEVEL_TO_HUMIDITY_PCT:
        return None                              # e.g. Parse_Error rows
    return w, h


def estimate_weather(image_path, cache_csv=None, allow_model=True):
    """Estimate wind speed and humidity for ONE image.

    Order of attempts:
      1. cache_csv (precomputed results, e.g. outputs/vlm_predictions.csv)
      2. the LLaVA model, if allow_model is True and a GPU is available
      3. fallback: DEFAULT_LEVEL for both variables
    Never raises and never returns a missing value. The result has
      "source": "cache" | "model" | "fallback"
      "fallback": True only when the defaults were used.
    """
    # 1. precomputed answer (works on any machine, no GPU needed)
    if cache_csv and os.path.exists(cache_csv):
        try:
            hit = _lookup(image_path, cache_csv)
            if hit:
                return {"wind_speed": hit[0], "humidity": hit[1],
                        "fallback": False, "source": "cache"}
        except Exception as e:
            print("cache lookup error:", e)

    # 2. the model (needs a GPU)
    w, h = None, None
    if allow_model and model_available():
        try:
            import torch
            from PIL import Image
            if "model" not in _state:
                load_model()
            processor, model = _state["processor"], _state["model"]
            with Image.open(image_path) as img:
                image = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE),
                                                  Image.Resampling.LANCZOS)
            inputs = processor(text=PROMPT, images=image,
                               return_tensors="pt").to(model.device, torch.float16)
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=25, do_sample=False)
            out = processor.batch_decode(ids, skip_special_tokens=True)[0] \
                           .split("ASSISTANT:")[-1]
            w, h = extract(out)
        except Exception as e:                   # keep the pipeline alive
            print("estimate_weather error:", e)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    # 3. result or fallback
    fb = (w is None) or (h is None)
    return {"wind_speed": w or DEFAULT_LEVEL,
            "humidity": h or DEFAULT_LEVEL,
            "fallback": fb,
            "source": "fallback" if fb else "model"}


def weather_to_numeric(result):
    """Convert the VLM levels to the numeric inputs of the decision tree."""
    return {
        "wind_kmh": LEVEL_TO_WIND_KMH[result["wind_speed"]],
        "humidity_pct": LEVEL_TO_HUMIDITY_PCT[result["humidity"]],
        "fallback": result["fallback"],
    }


# ---------------------------------------------------------------- dataset
def build_sample(kaggle_path, out_dir, plan=None, seed=SEED):
    """Stratified sample -> RGB, 512x512 JPEG (quality 95).

    NOTE: the original 1,000 images were drawn WITHOUT a seed and cannot be
    reproduced; the seed only makes future runs reproducible.
    """
    from PIL import Image
    plan = plan or {"train-smoke": 400, "test_big": 400, "train_fire": 200}
    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    for folder, n in plan.items():
        fp = os.path.join(kaggle_path, folder)
        if not os.path.exists(fp):
            print("Folder not found:", folder)
            continue
        names = sorted(os.listdir(fp))
        for name in random.sample(names, min(n, len(names))):
            try:
                with Image.open(os.path.join(fp, name)) as img:
                    img = img.convert("RGB").resize(
                        (IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
                    img.save(os.path.join(
                        out_dir, f"{folder}_{name.rsplit('.', 1)[0]}.jpg"),
                        "JPEG", quality=95)
            except Exception:
                pass


def run_batch(image_folder, csv_path, save_every=25):
    """Process a folder; resumable (re-run to continue from the CSV)."""
    import pandas as pd
    from tqdm import tqdm
    names = sorted(os.listdir(image_folder))
    rows = pd.read_csv(csv_path).to_dict("records") if os.path.exists(csv_path) else []
    done = {r["image_name"] for r in rows}
    for i, name in enumerate(tqdm([n for n in names if n not in done])):
        r = estimate_weather(os.path.join(image_folder, name))
        rows.append({"image_name": name,
                     "wind_speed": "Parse_Error" if r["fallback"] else r["wind_speed"],
                     "humidity": "Parse_Error" if r["fallback"] else r["humidity"]})
        if (i + 1) % save_every == 0:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(df["wind_speed"].value_counts(), "\n", df["humidity"].value_counts())
    print(pd.crosstab(df["wind_speed"], df["humidity"]))   # check pairings
    return df