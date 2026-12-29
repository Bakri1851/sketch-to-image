"""Score every image with the two measures.

Run from the project folder:  python -m src.score
Writes results/image_scores.csv (one row per image) and results/variety.csv
(one row per sketch and strength).
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.measures import load_lpips, sketch_error, variety


def wrong_sketches(rows):
    """Pair each sketch with the next one in its group, so never the same object."""
    groups = defaultdict(list)
    for row in rows:
        if row["sketch"] not in groups[row["group"]]:
            groups[row["group"]].append(row["sketch"])
    return {
        name: names[(i + 1) % len(names)]
        for names in groups.values() for i, name in enumerate(names)
    }


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def main():
    with open("outputs/run/images.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    wrong = wrong_sketches(rows)
    sketches = {name: np.asarray(Image.open(f"data/sketches/{name}.png")) for name in wrong}

    # The 8 seeds of each sketch and strength, kept together for variety.
    batches = defaultdict(list)
    for row in rows:
        batches[row["sketch"], row["strength"]].append(row)

    distance = load_lpips()
    image_scores, variety_scores = [], []
    for (sketch, strength), batch in tqdm(batches.items(), unit="batch"):
        images = [np.asarray(Image.open(row["file"])) for row in batch]
        for row, image in zip(batch, images):
            image_scores.append({
                "sketch": sketch, "group": row["group"], "subject": row["subject"],
                "strength": strength, "seed": row["seed"], "file": row["file"],
                "right": sketch_error(sketches[sketch], image),
                "wrong": sketch_error(sketches[wrong[sketch]], image),
            })
        variety_scores.append({
            "sketch": sketch, "group": batch[0]["group"], "subject": batch[0]["subject"],
            "strength": strength, "variety": variety(images, distance),
        })

    write(Path("results/image_scores.csv"), image_scores)
    write(Path("results/variety.csv"), variety_scores)
    missing = sum(math.isnan(s["right"]) for s in image_scores)
    print(f"{len(image_scores)} images scored, {missing} with no edges found")


if __name__ == "__main__":
    main()
