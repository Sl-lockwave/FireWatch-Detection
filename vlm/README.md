# VLM module: wind and humidity estimation

Module 2 of FireWatch-Detection. It takes **one ground-level photo** of a wildfire
scene and returns an estimate of the **wind speed** and the **air humidity** as
three levels (`Low`, `Medium`, `High`), using LLaVA-1.5-7B with few-shot
in-context learning. These levels are converted to numbers and given to the
decision tree together with the CNN output.

> The outputs are **visual estimates (pseudo-labels), not measurements.** The
> dataset has no weather ground truth, so they could not be evaluated
> quantitatively. See [Limitations](#limitations).

## Where it fits

```
satellite image  -> CNN ------------------------\
                                                 +-> decision tree -> alert level
ground-level photo -> VLM (this module) --------/
                      wind / humidity levels -> numbers
```

The CNN only works on Sentinel-2 false-colour satellite images and the VLM only
makes sense on a ground-level photo with a visible smoke plume, so each scenario
takes **two inputs**, one for each module.

## Folder content

```
vlm/
├── README.md
├── requirements.txt          # only needed to run the LLaVA model (GPU)
├── src/
│   ├── vlm_module.py         # the module used by the app
│   └── data.ipynb            # experiments: sampling, teacher run, prompts, tests
└── outputs/
    ├── vlm_predictions.csv               # FINAL results, 1,000 images
    ├── vlm_predictions_first_prompt.csv  # first prompt (869 parse errors), kept for the report
    ├── vlm_sensitivity_100.csv           # test with wind and humidity asked separately
    ├── teacher_descriptions.csv          # 59 descriptions from the abandoned Groq teacher
    └── dataset_exploration.png           # figure of the report
```

The 1,000 images themselves are not in the repository (large, and public on
Kaggle: `kutaykutlu/forest-fire`). `image_name` in the CSV files tells which
ones were used.

## Usage

Run from the **repository root**.

```python
import sys
sys.path.append("vlm/src")
from vlm_module import estimate_weather, weather_to_numeric

# Laptop / demo (no GPU): read the precomputed answer
r = estimate_weather("some_image.jpg",
                     cache_csv="vlm/outputs/vlm_predictions.csv",
                     allow_model=False)

# GPU machine (Kaggle, Colab): run the model on any image
r = estimate_weather("some_image.jpg")

print(r)                      # {'wind_speed': 'Low', 'humidity': 'High', 'fallback': False, 'source': 'cache'}
print(weather_to_numeric(r))  # {'wind_kmh': 10, 'humidity_pct': 80, 'fallback': False}
```

`estimate_weather` tries, in order:

1. the **precomputed CSV** (matched on the file name; works on any machine),
2. the **LLaVA model**, only if a GPU is detected,
3. the **fallback**: `Medium` / `Medium` with `fallback=True`.

It never raises and never returns a missing value, so the decision tree always
receives a valid input. `source` tells where the answer came from (`cache`,
`model` or `fallback`).

**The cache only knows the 1,000 images of the CSV.** Demo images must come from
that set, otherwise the fallback is returned.

### Mapping to numbers


| Level  | Wind speed (km/h) | Humidity (%) |
|--------|-------------------|--------------|
| Low    | 10                | 25           |
| Medium | 25                | 50           |
| High   | 45                | 80           |

These are conventions chosen by the team, not measurements.

## Running the model

Needs a GPU with about 16 GB (a Kaggle T4 works): LLaVA-1.5-7B in float16 uses
about 14 GB. On a CPU laptop it is not practical.

```bash
pip install -r vlm/requirements.txt   # use a separate environment from the app
```

The Groq teacher experiment in the notebook needs `GROQ_API_KEY` as an
environment variable. **Never write a key in the code.**

## How it works

- **Model:** `llava-hf/llava-1.5-7b-hf`, float16, no quantization.
- **Preprocessing:** RGB conversion, resize to 512x512 (Lanczos).
- **Prompt:** five written examples, the instruction to always give a best
  estimate, and the start of the answer pre-filled (`{"wind_speed": "`) so the
  model can only continue with a level.
- **Decoding:** greedy (`do_sample=False`), 25 new tokens, so the same image always
  gives the same answer. Levels are read with a regular expression that only accepts
  Low, Medium or High.

## Results (1,000 images, 0 parse errors)

| Variable   | Low  | Medium | High |
|------------|------|--------|------|
| Wind speed | 680  | 256    | 64   |
| Humidity   | 337  | 256    | 407  |

| Wind \ Humidity | Low | Medium | High |
|-----------------|-----|--------|------|
| Low             | 273 | 0      | 407  |
| Medium          | 0   | 256    | 0    |
| High            | 64  | 0      | 0    |

Checks: `estimate_weather` reproduces the saved results (20 / 20 identical images,
5 per combination); missing and corrupted files return the fallback.

## Limitations

- **No ground truth:** no quantitative evaluation is possible.
- **Template copying:** only 4 of the 9 combinations occur and each matches a
  prompt example (medium wind always comes with medium humidity, high wind with
  low humidity).
- **Prompt dependence:** asking the two questions separately (100 images,
  `vlm_sensitivity_100.csv`) changes the humidity distribution completely
  ("High" disappears). Humidity mostly reflects the prompt, not the image.
- **Close-ups:** 200 of the 1,000 images are close-ups of flames, from which wind
  and humidity cannot be inferred.
- **Resizing** to 512x512 changes the aspect ratio and may distort the plume tilt.
- **Non-reproducible sample:** the 1,000 images were drawn without a fixed seed.
  `build_sample` in `vlm_module.py` uses seed 42, but it would draw a different set.
- **Teacher experiment:** only 59 of 200 Groq descriptions were obtained (daily
  token limit), so it was abandoned.

The full methodology (seven approaches tested) is in the project report, VLM chapter.