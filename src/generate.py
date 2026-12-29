"""Generate images across control strengths and seeds, saving settings.

Run from the project folder:
  python -m src.generate --trial    # 12 images, to check everything works
  python -m src.generate            # all 1,440

Stop it any time with Ctrl+C. Run it again and it skips what is already saved.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import diffusers
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.pipeline import (
    BASE, CONTROLNET, GUIDANCE, LCM_LORA, SIZE, STEPS, generate_image, load_pipeline,
)

STRENGTHS = [0, 0.25, 0.5, 0.75, 1.0, 1.5]
# The same 8 seeds everywhere, so two strengths differ only in strength.
SEEDS = range(8)
FOLDER = Path("outputs/run")


def image_path(sketch, strength, seed):
    return FOLDER / sketch / f"strength{strength:.2f}_seed{seed}.png"


def check_locked():
    """Stop if a sketch or prompt has changed since they were fixed."""
    for line in Path("data/locked.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} has changed since the inputs were locked.")


def check_settings():
    """Record the settings, and refuse to mix images made with different ones."""
    settings = dict(
        base=BASE, controlnet=CONTROLNET, lora=LCM_LORA, size=SIZE, steps=STEPS,
        guidance=GUIDANCE, strengths=STRENGTHS, seeds=list(SEEDS),
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        diffusers=diffusers.__version__,
    )
    saved = FOLDER / "settings.json"
    if saved.exists() and json.loads(saved.read_text()) != settings:
        raise SystemExit(f"Settings differ from {saved}. Move the old images away first.")
    FOLDER.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(settings, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true", help="first sketch, 2 seeds")
    trial = parser.parse_args().trial

    check_locked()
    with open("data/prompts.csv", newline="") as f:
        items = list(csv.DictReader(f))
    jobs = [
        dict(item, strength=strength, seed=seed, file=image_path(item["sketch"], strength, seed).as_posix())
        for item in items for strength in STRENGTHS for seed in SEEDS
    ]
    if trial:
        jobs = [j for j in jobs if j["sketch"] == items[0]["sketch"] and j["seed"] < 2]
    todo = [j for j in jobs if not Path(j["file"]).exists()]
    print(f"{len(jobs)} images wanted, {len(jobs) - len(todo)} already saved, {len(todo)} to make")

    if todo:
        pipe = load_pipeline()
        pipe.set_progress_bar_config(disable=True)
        check_settings()
        for job in tqdm(todo, unit="image"):
            sketch = np.asarray(Image.open(f"data/sketches/{job['sketch']}.png"))
            image = generate_image(pipe, sketch, job["prompt"], job["seed"], job["strength"])
            path = Path(job["file"])
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write under another name first, so stopping midway cannot leave a
            # half-written image that looks finished.
            partial = path.with_suffix(".partial")
            image.save(partial, format="PNG")
            partial.replace(path)

    # One row per image: which sketch, prompt, strength and seed made it.
    listing = FOLDER / ("trial.csv" if trial else "images.csv")
    with listing.open("w", newline="") as f:
        writer = csv.DictWriter(f, jobs[0])
        writer.writeheader()
        writer.writerows(jobs)
    print(f"Done. Images are listed in {listing}")


if __name__ == "__main__":
    main()
