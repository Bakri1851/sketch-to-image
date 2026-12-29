"""One rough house, shared by the Stage 1 checks."""
import cv2
import numpy as np

from src.pipeline import SIZE

PROMPT = "a small stone cottage with a red door, green hills, photograph"


def draw_house():
    """White lines on a black background."""
    s = np.zeros((SIZE, SIZE), dtype=np.uint8)
    line = dict(color=255, thickness=6, lineType=cv2.LINE_AA)
    roof = np.array([[105, 250], [255, 120], [405, 250]])
    cv2.polylines(s, [roof], True, **line)
    cv2.rectangle(s, (130, 250), (380, 430), **line)  # walls
    cv2.rectangle(s, (225, 330), (285, 430), **line)  # door
    cv2.rectangle(s, (155, 290), (205, 340), **line)  # left window
    cv2.rectangle(s, (305, 290), (355, 340), **line)  # right window
    cv2.line(s, (20, 430), (490, 430), **line)        # ground
    return s
