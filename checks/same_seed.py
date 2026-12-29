"""Same seed and settings give the same image twice.

Run from the project folder:  python -m checks.same_seed
Run it twice. The second run also compares against the first run's image.
"""
from pathlib import Path

import diffusers
import numpy as np
import torch
from PIL import Image

from checks.example_sketch import PROMPT, draw_house
from src.pipeline import generate_image, load_pipeline

SAVED = Path("outputs/stage1/same_seed.png")


def report(name, a, b):
    diff = np.abs(np.asarray(a).astype(int) - np.asarray(b).astype(int)).max()
    print(f"{name}: {'PASS' if diff == 0 else 'FAIL'} (largest pixel difference {diff})")


def main():
    pipe = load_pipeline()
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | diffusers {diffusers.__version__}")

    sketch = draw_house()
    first = generate_image(pipe, sketch, PROMPT, seed=0)
    second = generate_image(pipe, sketch, PROMPT, seed=0)
    report("Twice in this run", first, second)

    if SAVED.exists():
        report("Against the saved run", first, Image.open(SAVED))
    else:
        SAVED.parent.mkdir(parents=True, exist_ok=True)
        first.save(SAVED)
        print(f"Saved {SAVED}. Run this again to compare across runs.")


if __name__ == "__main__":
    main()
