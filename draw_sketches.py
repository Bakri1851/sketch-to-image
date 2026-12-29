"""Draw the 30 fixed sketches, one prompt at a time.

Run from the project folder:  python draw_sketches.py
Each sketch is saved to data/sketches as white lines on black. Close it and
come back any time: it opens at the first sketch you have not drawn.
"""
import csv
from pathlib import Path

import gradio as gr
from PIL import Image

from app import SELECT_BRUSH, canvas_to_sketch, make_canvas

FOLDER = Path("data/sketches")
HOW_TO_DRAW = {
    "simple": "Draw it neatly, with clean outlines. No shading.",
    "scene": "Draw the main shapes only. No shading.",
    "messy": "Draw it fast and badly: wobbly lines, gaps, overlapping strokes.",
}

with open("data/prompts.csv", newline="") as f:
    ITEMS = list(csv.DictReader(f))


# Setting the canvas to None from Python leaves old strokes behind, so press its
# own clear button. That also reselects the brush, through canvas.clear below.
CLEAR_CANVAS = """() => document.querySelector('#sketch button[aria-label="Clear canvas"]').click()"""


def path(i):
    return FOLDER / f"{ITEMS[i]['sketch']}.png"


def first_missing():
    return next((i for i in range(len(ITEMS)) if not path(i).exists()), 0)


def show(i):
    """What the page displays for sketch i: number, text, saved copy."""
    item = ITEMS[i]
    done = sum(path(k).exists() for k in range(len(ITEMS)))
    text = (
        f"## {i + 1} of {len(ITEMS)}: {item['prompt'].removeprefix('a photograph of ')}\n"
        f"**{item['group'].capitalize()}.** {HOW_TO_DRAW[item['group']]}\n\n{done} of {len(ITEMS)} saved."
    )
    if done == len(ITEMS):
        text += " **All done.** You can close this page."
    saved = Image.open(path(i)).copy() if path(i).exists() else None
    return i, text, saved


def save(i, canvas):
    sketch = canvas_to_sketch(canvas)
    if sketch is None:
        # A warning, not an error: an error would cover the canvas and block drawing.
        gr.Warning("Draw something first.")
        return gr.skip(), gr.skip(), gr.skip()
    FOLDER.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sketch).save(path(i))
    return show(min(i + 1, len(ITEMS) - 1))


with gr.Blocks(title="Draw the sketches") as page:
    index = gr.State(0)
    text = gr.Markdown()
    with gr.Row():
        with gr.Column(scale=2):
            canvas = make_canvas()
            save_button = gr.Button("Save and next", variant="primary")
            with gr.Row():
                back = gr.Button("Back")
                skip = gr.Button("Skip")
        saved = gr.Image(label="Already saved (saving again replaces it)", interactive=False)

    outputs = [index, text, saved]
    page.load(lambda: show(first_missing()), None, outputs).then(None, js=SELECT_BRUSH)
    save_button.click(save, [index, canvas], outputs).then(None, js=CLEAR_CANVAS)
    back.click(lambda i: show(max(i - 1, 0)), index, outputs).then(None, js=CLEAR_CANVAS)
    skip.click(lambda i: show(min(i + 1, len(ITEMS) - 1)), index, outputs).then(None, js=CLEAR_CANVAS)
    canvas.clear(None, js=SELECT_BRUSH)


if __name__ == "__main__":
    page.launch(inbrowser=True)
