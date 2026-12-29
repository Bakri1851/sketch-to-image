"""At strength 0, two different sketches give the same image.

Run from the project folder:  python -m checks.strength_zero
The chance baseline relies on this. The same comparison at strength 1 must
differ, otherwise the check would pass even if sketches were always ignored.
"""
import cv2
import numpy as np

from checks.example_sketch import PROMPT, draw_house
from src.pipeline import SIZE, generate_image, load_pipeline


def largest_difference(pipe, strength):
    circle = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.circle(circle, (SIZE // 2, SIZE // 2), 150, 255, 6)
    a, b = [
        np.asarray(generate_image(pipe, s, PROMPT, seed=0, strength=strength)).astype(int)
        for s in (draw_house(), circle)
    ]
    return np.abs(a - b).max()


def main():
    pipe = load_pipeline()
    zero, one = largest_difference(pipe, 0), largest_difference(pipe, 1)
    print(f"Strength 0, images match: {'PASS' if zero == 0 else 'FAIL'} (largest pixel difference {zero})")
    print(f"Strength 1, images differ: {'PASS' if one > 0 else 'FAIL'} (largest pixel difference {one})")


if __name__ == "__main__":
    main()
