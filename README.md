# Does the image follow the sketch, and what does that cost?

A sketch-to-image app that runs on a laptop GPU, and a measurement of what happens as the sketch gets more control over the image.

It is built with three pretrained models. No model was trained for this project.

## Demo

![Drawing a mug and generating an image from it, twice](figures/demo.gif)

*Drawing is sped up 3 times. Generating is in real time. The first image after starting the app is slower than the rest. The two images use different seeds, at strengths 1.0 and 0.75.*

Runs in 0.92 s per image at 3.5 GB peak GPU memory (RTX 5070 Laptop, 8 GB, 512 x 512, 4 steps).

## Main plot

![Sketch error against variety at six control strengths](figures/main_plot.png)

## Finding

- **What was found:** turning control strength up to about 0.75 makes images follow the sketch much more closely, with the average error falling from 32 to 5 pixels. Going on to 1.0 gives no measurable improvement, while variety between seeds keeps falling.
- **How sure:** this held on average across 30 sketches and 1,440 images. The measure also agreed with a blind check by eye: a "follows" image had the lower error than a "does not follow" image 85% of the time in round 1 and 96% in round 2.
- **Main limitation:** the measure misses soft or faint outlines, so some images that follow the sketch well score badly. The rise in error at strength 1.5 is probably this and not worse following.

| Control strength | Error, own sketch (px) | Error, wrong sketch (px) | Variety (LPIPS) |
|---|---|---|---|
| 0 (sketch ignored) | 32.3 | 36.1 | 0.81 |
| 0.25 | 15.1 | 28.3 | 0.71 |
| 0.5 | 7.2 | 27.7 | 0.59 |
| 0.75 | 5.2 | 28.0 | 0.54 |
| 1.0 | 5.2 | 29.6 | 0.51 |
| 1.5 | 6.7 | 32.9 | 0.46 |

From 0.75 to 1.0, error changes by -0.07 px (95% range -0.55 to 0.40) and variety by -0.032 (-0.044 to -0.020). Ranges come from resampling the 20 subjects.

![One sketch from each group at every strength](figures/grid.png)

*The first sketch in each group with seed 0, so the examples are not picked for their looks.*

## How it was measured

**Following the sketch.** Find the edges in the image. For every pixel on a sketch line, take the distance to the nearest edge, then average. It is measured from the sketch to the image, because a good image has many edges that were never drawn.

**Variety.** For each sketch and strength, the average LPIPS distance over all 28 pairs of the 8 seeds.

**Baselines.** Strength 0, where the sketch has no effect, and scoring each image against a different sketch.

**Fixed in advance.** The sketches, prompts and measure settings were fixed before the full run. The settings were chosen on separate test images.

## Limits

- Coarse texture can fool the sketch measure: a patch of hedge with no house in it scored as well as a real match.
- It is weaker on close calls. At strength 0.25 alone, agreement with the blind check was 48% (12 images) in round 1 and 80% (15 images) in round 2. 50% is a coin toss.
- The blind check was done by one person. Round 1 was too lenient, with 43 "yes" and 7 "no", so round 2 used a stricter rule and more images from low strengths. That was decided before any scores were calculated.
- LPIPS responds to colour as well as shape, so high variety does not have to mean different layouts.
- Neither measure covers how well the prompt is followed.
- At strength 0 an image is still slightly closer to its own sketch than to a wrong one, probably because the prompt alone suggests the right kind of shape.
- One base model, one ControlNet, 4 steps and guidance 1.5. Other settings may behave differently.

## Speed and memory

| Mode | Median (s) | Slowest (s) | Peak memory used (GB) |
|---|---|---|---|
| Fully on GPU | 0.92 | 0.96 | 3.47 |
| With CPU offload | 2.58 | 3.12 | 2.65 |

20 images after a warm-up.

## Inputs

30 sketches and prompts, fixed on 29 Dec 2026 before the full run. File hashes are in `data/locked.sha256`.

The sketches were drawn by an AI assistant (the Claude browser extension) in this project's drawing page. They are not human drawings. The "messy" group is the 10 simple objects again with wobbly, broken and repeated lines in nearly the same positions, using the same prompts. It tests mild line noise, not how people draw badly. The messy mug also has steam that the neat one lacks.

At strength 0 the simple and messy versions give identical images, because only the sketch differs. That makes 80 of the 1,440 images exact copies.

## How to run

Needs an NVIDIA GPU and Python 3.11 or later. Install the CUDA build of PyTorch first, from [pytorch.org](https://pytorch.org/get-started/locally/).

```
pip install -r requirements.txt
python app.py                      # the app
python -m src.generate             # make the 1,440 images (about 30 minutes)
python -m src.score                # score them
python -m src.summary              # averages by strength
python -m src.plots                # both figures
python -m checks.compare_blind     # measure against the blind check
```

Tests of the measures: `python -m checks.sketch_error`, `checks.variety` and `checks.summary`. `checks.variety` needs the output of `python -m checks.line_colour`.

## Models

- [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (CreativeML OpenRAIL-M)
- [ControlNet 1.1 scribble](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble) (OpenRAIL)
- [LCM-LoRA for SD 1.5](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) (OpenRAIL++)

## Who did what

Built by Bakri with a lot of help from Claude, an AI assistant. Bakri wrote the core of the sketch measure, ran everything and did the blind check. Claude wrote most of the other code, tuned the edge settings and drafted this README.
