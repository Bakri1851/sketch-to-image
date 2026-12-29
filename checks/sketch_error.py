"""Test sketch_error on made-up pictures where the right answer is known.

Run from the project folder:  python -m checks.sketch_error
Needs no models, so it takes a second.
"""
import cv2
import numpy as np

from src.measures import sketch_error


def line_at(x):
    s = np.zeros((512, 512), dtype=np.uint8)
    cv2.line(s, (x, 100), (x, 400), 255, 6)
    return s


def as_image(grey):
    return np.repeat(grey[:, :, None], 3, axis=2)


def report(name, passed, value):
    print(f"{'PASS' if passed else 'FAIL'}  {name} (got {value:.1f})")


def main():
    sketch = line_at(200)

    exact = sketch_error(sketch, as_image(sketch))
    report("Image matches the sketch: under 3 px", exact < 3, exact)

    moved = sketch_error(sketch, as_image(line_at(240)))
    report("Same line moved 40 px: between 34 and 42 px", 34 < moved < 42, moved)

    # A good image has many edges that were never drawn. They must not hurt it.
    busy = line_at(200)
    cv2.circle(busy, (400, 250), 80, 255, 6)
    extra = sketch_error(sketch, as_image(busy))
    report("Extra shapes elsewhere: no worse than an exact match", extra <= exact + 0.01, extra)


if __name__ == "__main__":
    main()
