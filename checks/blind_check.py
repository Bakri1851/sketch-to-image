"""Judge 50 random images by eye, without seeing their settings.

Run from the project folder:
  python -m checks.blind_check             # round 1
  python -m checks.blind_check --second    # round 2
Do both before looking at any scores. Answers are saved after every click, so
you can stop and come back.

Round 1 was a plain random 50. It gave 43 yes and 7 no, too few "no" answers to
test the measure, and "yes" was often given for the right object in the wrong
place. Round 2 has a stricter rule, draws the sketch over the image, and takes
more images from low strengths. Both rounds are kept and reported.
"""
import argparse
import csv
import random
from pathlib import Path

import gradio as gr
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--second", action="store_true")
SECOND = parser.parse_args().second

FIRST_SAVED = Path("results/blind_check.csv")
SAVED = Path("results/blind_check_2.csv") if SECOND else FIRST_SAVED
COUNT = 50
RULE = (
    "**Yes** only if most of the red lines land on the matching parts of the picture. "
    "The right object in the wrong place, size or angle is a **No**. Ignore colour and style."
    if SECOND else
    "**Yes** if the main shapes are where the lines are, at about the same size. "
    "Ignore colour, style, extra objects and whether it is a good picture."
)


def choose():
    """The same 50 every time. Leaves out the trial images, already seen."""
    with open("outputs/run/trial.csv", newline="") as f:
        seen = {row["file"] for row in csv.DictReader(f)}
    with open("outputs/run/images.csv", newline="") as f:
        unseen = [row for row in csv.DictReader(f) if row["file"] not in seen]
    first = random.Random(2026).sample(unseen, COUNT)
    if not SECOND:
        return first

    used = {row["file"] for row in first}
    rng = random.Random(2027)
    second = []
    for strengths, count in ((("0",), 15), (("0.25",), 15), (("0.5",), 10), (("0.75", "1.0", "1.5"), 10)):
        # At strength 0 a messy image is a copy of the simple one, so skip those.
        pool = [
            row for row in unseen
            if row["strength"] in strengths and row["file"] not in used
            and not (row["strength"] == "0" and row["group"] == "messy")
        ]
        second += rng.sample(pool, count)
    rng.shuffle(second)
    return second


ITEMS = choose()


def draw_over(sketch, image):
    """The image, slightly faded, with the sketch lines in red."""
    faded = Image.blend(image, Image.new("RGB", image.size, "white"), 0.25)
    faded.paste((255, 0, 0), mask=sketch)
    return faded


def load_answers():
    if not SAVED.exists():
        return []
    with SAVED.open(newline="") as f:
        return [row["follows"] for row in csv.DictReader(f)]


def save_answers(answers):
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    with SAVED.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "sketch", "follows"])
        for item, answer in zip(ITEMS, answers):
            writer.writerow([item["file"], item["sketch"], answer])


def show():
    done = len(load_answers())
    if done == COUNT:
        return "## All 50 done\nYou can close this page.", None, None, None
    item = ITEMS[done]
    # Opened as pictures, so the page never shows a file name with the strength in it.
    sketch = Image.open(f"data/sketches/{item['sketch']}.png").copy()
    image = Image.open(item["file"]).copy()
    return f"## {done + 1} of {COUNT}: does the image follow the sketch?\n{RULE}", sketch, image, draw_over(sketch, image) if SECOND else None


def answer(value):
    answers = load_answers()
    if len(answers) < COUNT:
        save_answers(answers + [value])
    return show()


def undo():
    save_answers(load_answers()[:-1])
    return show()


with gr.Blocks(title="Blind check") as page:
    text = gr.Markdown()
    with gr.Row():
        sketch = gr.Image(label="Sketch", interactive=False, height=512, buttons=[])
        image = gr.Image(label="Image", interactive=False, height=512, buttons=[])
        overlay = gr.Image(label="Sketch over image", interactive=False, height=512, buttons=[], visible=SECOND)
    with gr.Row():
        yes = gr.Button("Yes, it follows", variant="primary")
        no = gr.Button("No, it doesn't", variant="primary")
        back = gr.Button("Undo last answer")
    outputs = [text, sketch, image, overlay]
    page.load(show, None, outputs)
    yes.click(lambda: answer("yes"), None, outputs)
    no.click(lambda: answer("no"), None, outputs)
    back.click(undo, None, outputs)


if __name__ == "__main__":
    page.launch(inbrowser=True)
