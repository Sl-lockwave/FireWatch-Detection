"""
Does the model really use the wind and the humidity?
We give it the same fire with different weather and look at what changes.
Run from the lstm folder:  python src/wind_test.py
"""

import numpy as np

from predict import predict_spread

mask = np.zeros((32, 32))
mask[15:18, 15:18] = 1      # a 3 x 3 fire in the middle (its center is square 16, 16)

print("WIND (29 km/h, humidity 30%): how far the center of the fire moves at t+3")
for name, degrees in [("right", 0), ("down", 90), ("left", 180), ("up", 270)]:
    result = predict_spread(mask, 29, degrees, 30, steps=3)
    ys, xs = np.nonzero(result["masks"][-1])
    print(f"  wind to the {name:5s}: right(+)/left(-) {xs.mean() - 16:+.2f} | "
          f"down(+)/up(-) {ys.mean() - 16:+.2f} | burning cells {result['burning_cells']}")

print("\nHUMIDITY (wind 10 km/h to the right): burning cells now, t+1, t+2, t+3")
for humidity in [20, 50, 90]:
    result = predict_spread(mask, 10, 0, humidity, steps=3)
    print(f"  humidity {humidity}%: {result['burning_cells']}")