"""Gradio sketch-to-image app.

Run from the project folder:  python app.py
The models are pretrained. This app runs them, it does not train them.
"""
import random

import gradio as gr
import numpy as np

from src.pipeline import SIZE, STEPS, generate_image, load_pipeline

MAX_SEED = 2**31 - 1

# Gradio's canvas ignores drawing until a tool is picked, so pick the brush
# when the page opens and after the canvas is cleared. It tries for 10 seconds while the canvas loads.
SELECT_BRUSH = """() => {
    let tries = 0;
    const timer = setInterval(() => {
        const brush = document.querySelector('#sketch button[aria-label="Brush"]');
        if (brush) brush.click();
        if (brush || ++tries > 50) clearInterval(timer);
    }, 200);
}"""


def canvas_to_sketch(canvas):
    """Black drawing on a white canvas -> white lines on black, for ControlNet."""
    if canvas is None or canvas["composite"] is None:
        return None
    grey = np.asarray(canvas["composite"].convert("L"))
    if grey.min() > 250:  # nothing drawn
        return None
    # People draw black on white. Stage 1 showed the model follows white on
    # black more closely, so invert here.
    return 255 - grey


def make_canvas():
    return gr.Sketchpad(
        label="Your sketch",
        elem_id="sketch",
        type="pil",
        canvas_size=(SIZE, SIZE),  # same size as the image, so no rescaling
        fixed_canvas=True,
        # default_size is a radius: 3 gives the 6-pixel lines tested in Stage 1
        brush=gr.Brush(default_size=3, colors=["#000000"], color_mode="fixed"),
        layers=False,
        transforms=(),
        height=600,
    )


def build_app(pipe):
    def run(canvas, prompt, strength, steps, lock_seed, seed):
        sketch = canvas_to_sketch(canvas)
        if sketch is None:
            raise gr.Error("Draw something in the box first.", print_exception=False)
        if not prompt.strip():
            raise gr.Error("Describe the image you want first.", print_exception=False)
        # The seed used is sent back to the box, so any image can be repeated.
        seed = int(seed or 0) if lock_seed else random.randint(0, MAX_SEED)
        return generate_image(pipe, sketch, prompt, seed, strength, int(steps)), seed

    with gr.Blocks(title="Sketch to image") as app:
        gr.Markdown("# Sketch to image\nDraw a rough sketch, describe it, then press **Generate**. If the pen stops drawing, click the brush icon.")
        with gr.Row():
            with gr.Column():
                canvas = make_canvas()
                prompt = gr.Textbox(
                    label="What is it?",
                    placeholder="a small stone cottage with a red door, photograph",
                )
                generate = gr.Button("Generate", variant="primary")
            with gr.Column():
                image = gr.Image(label="Result", type="pil", format="png", interactive=False)
                strength = gr.Slider(
                    0, 1.5, value=1.0, step=0.05, label="Control strength",
                    info="How closely to follow the sketch. 0 ignores it.",
                )
                steps = gr.Slider(
                    1, 8, value=STEPS, step=1, label="Steps",
                    info="More steps take longer. 4 is the usual choice.",
                )
                lock_seed = gr.Checkbox(
                    label="Lock seed",
                    info="On: same settings give the same image. Off: a new variation each time.",
                )
                seed = gr.Number(label="Seed", value=0, precision=0, minimum=0, maximum=MAX_SEED)

        gr.on(
            [generate.click, prompt.submit],
            run,
            inputs=[canvas, prompt, strength, steps, lock_seed, seed],
            outputs=[image, seed],
        )
        app.load(None, js=SELECT_BRUSH)
        canvas.clear(None, js=SELECT_BRUSH)
    return app


if __name__ == "__main__":
    build_app(load_pipeline()).launch(inbrowser=True)
