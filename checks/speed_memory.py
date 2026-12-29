"""Time per image and peak GPU memory.

Run from the project folder, with the app closed and the laptop plugged in:
  python -m checks.speed_memory
  python -m checks.speed_memory --offload
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from checks.example_sketch import PROMPT, draw_house
from src.pipeline import GUIDANCE, SIZE, STEPS, generate_image, load_pipeline

RUNS = 20
SAVED = Path("results/speed_memory.csv")
GB = 1024**3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offload", action="store_true")
    offload = parser.parse_args().offload

    pipe = load_pipeline(offload=offload)
    pipe.set_progress_bar_config(disable=True)
    sketch = draw_house()

    # The first image is slower because the GPU is still setting up, so it is
    # made but not counted.
    generate_image(pipe, sketch, PROMPT, seed=0)

    torch.cuda.reset_peak_memory_stats()
    times = []
    for seed in range(1, RUNS + 1):
        start = time.perf_counter()
        # Returns a finished picture, so the timing covers the whole job:
        # reading the prompt, the steps, and turning the result into pixels.
        generate_image(pipe, sketch, PROMPT, seed=seed)
        times.append(time.perf_counter() - start)

    row = {
        "mode": "offload" if offload else "gpu",
        "median_s": round(statistics.median(times), 3),
        "slowest_s": round(max(times), 3),
        # Used by the models and images, then what PyTorch set aside in total.
        "peak_used_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / GB, 2),
        "images": RUNS, "steps": STEPS, "guidance": GUIDANCE, "size": SIZE,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
    }
    for key, value in row.items():
        print(f"{key}: {value}")

    new_file = not SAVED.exists()
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    with SAVED.open("a", newline="") as f:
        writer = csv.DictWriter(f, row)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"Added to {SAVED}")


if __name__ == "__main__":
    main()
