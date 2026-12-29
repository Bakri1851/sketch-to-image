"""White-on-black against black-on-white sketches.

Run from the project folder:  python -m checks.line_colour
Left column: white lines on black. Right column: black lines on white.
Top row: the sketches. Rows below: one seed each.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from checks.example_sketch import PROMPT, draw_house
from src.pipeline import generate_image, load_pipeline

SAVED = Path("outputs/stage1/line_colour.png")
SEEDS = [0, 1, 2]


def main():
    white_on_black = draw_house()
    versions = [white_on_black, 255 - white_on_black]
    pipe = load_pipeline()

    rows = [np.hstack([np.asarray(Image.fromarray(v).convert("RGB")) for v in versions])]
    for seed in SEEDS:
        images = [generate_image(pipe, v, PROMPT, seed=seed) for v in versions]
        rows.append(np.hstack([np.asarray(im) for im in images]))

    SAVED.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(SAVED)
    print(f"Open {SAVED}: in which column do the walls, roof and door follow the sketch?")


if __name__ == "__main__":
    main()
