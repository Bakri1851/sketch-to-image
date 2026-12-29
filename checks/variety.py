"""Test variety on made-up cases, then on the real Stage 1 images.

Run from the project folder:  python -m checks.variety
"""
import numpy as np
from PIL import Image

from src.measures import load_lpips, variety


def report(name, passed, value):
    print(f"{'PASS' if passed else 'FAIL'}  {name} (got {value:.3f})")


def main():
    # Stand-in images and distance, so the right answer can be worked out by hand.
    gap = lambda a, b: abs(a - b)
    same = variety([5, 5, 5, 5], gap)
    report("Identical images: 0", same == 0, same)
    # Pairs of 0, 1, 5 are 1, 5 and 4 apart, so the average is 10 / 3.
    three = variety([0, 1, 5], gap)
    report("0, 1 and 5: 3.333", abs(three - 10 / 3) < 1e-6, three)
    count = []
    variety(list(range(8)), lambda a, b: count.append(1) or 0)
    report("8 images: 28 pairs", len(count) == 28, len(count))

    # Rows 1 to 3 of the left column are seeds 0, 1 and 2 of the same sketch.
    sheet = np.asarray(Image.open("outputs/stage1/line_colour.png").convert("RGB"))
    houses = [sheet[512 * r : 512 * (r + 1), :512] for r in (1, 2, 3)]
    lpips_distance = load_lpips()
    copies = variety([houses[0]] * 3, lpips_distance)
    report("LPIPS, one house three times: 0", copies < 1e-4, copies)
    seeds = variety(houses, lpips_distance)
    report("LPIPS, three seeds: above 0", seeds > 0.01, seeds)


if __name__ == "__main__":
    main()
