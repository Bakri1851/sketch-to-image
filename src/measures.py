"""Sketch-to-image edge distance and variety between seeds."""
import itertools
from pathlib import Path

import cv2
import numpy as np


def sketch_error(sketch, image):
    """Average distance, in pixels, from the sketch lines to the image's edges.

    sketch: 512 x 512 uint8, white lines (255) on black (0)
    image:  512 x 512 x 3 uint8, RGB
    Returns one number. Lower means the image follows the sketch more closely.
    """

    # 1. Find the image's edges: 255 on edges and 0 everywhere else.
    #    Blur first, so fine texture is not counted as edges.
    #    Search red, green and blue separately, because two colours can look
    #    the same in greyscale. An edge in any of them counts.
    #    Settings were chosen on the Stage 1 images only, then fixed.
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    edges = np.max([cv2.Canny(channel, 50, 100) for channel in cv2.split(blurred)], axis=0)
    if edges.max() == 0:
        return np.nan  # no edges, so no answer: count these, do not hide them

    # 2. For every pixel, get the distance to the nearest edge with
    #    cv2.distanceTransform. Careful: it measures the distance to the
    #    nearest ZERO pixel, so what must you do to the edges first?

    edges = 255 - edges
    distances = cv2.distanceTransform(edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


    # 3. Keep only the distances at sketch line pixels, and average them.

    distances = distances[sketch > 0]
    return np.mean(distances)


def load_lpips():
    """Return a function giving the LPIPS distance between two RGB images.

    LPIPS passes both images through a pretrained network and compares what it
    responds to. 0 means identical. Higher means they look more different.
    """
    import lpips
    import torch

    # The file with LPIPS's own small weights is in an old format that recent
    # PyTorch refuses by default. Load that one file by hand: it came with the
    # lpips package. pretrained=False only skips that step, and the AlexNet
    # inside is still the pretrained one.
    model = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
    weights = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
    found = model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)
    assert not found.unexpected_keys, "LPIPS weights did not match the model"
    model = model.to("cuda").eval()

    @torch.no_grad()
    def distance(a, b):
        # im2tensor rescales 0..255 to -1..1, which LPIPS expects.
        a, b = (lpips.im2tensor(np.array(x)).to("cuda") for x in (a, b))
        return model(a, b).item()

    return distance


def variety(images, distance):
    """Average distance over every pair of images. Higher means more varied.

    images:   a list of images made from the same sketch, prompt and strength,
              with different seeds
    distance: a function, distance(a, b), returning one number
    """
    # 1. Go through every pair once. itertools.combinations(images, 2) gives
    #    them: no image with itself, and no pair counted twice.

    # 2. Get the distance for each pair, and return the average.

    distances = [distance(a, b) for a, b in itertools.combinations(images, 2)]
    return np.mean(distances)
