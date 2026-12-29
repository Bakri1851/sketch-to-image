# Stage 1 notes (29 Dec 2026)

Setup: RTX 5070 Laptop GPU (8 GB), torch 2.11.0+cu128, diffusers 0.43.0.
SD 1.5 + scribble ControlNet + LCM-LoRA, all pretrained. 512 x 512, 4 steps,
guidance 1.5, control strength 1.0.

## Same seed (`python -m checks.same_seed`)
Pass. Pixel-identical twice within a run and across two separate runs.

## Line colour (`python -m checks.line_colour`)
**Use white lines on black.** Judged by eye on one sketch and 3 seeds.

- White on black: roof, walls, windows, door and ground sit on the drawn lines.
- Black on white: still a recognisable house in the right place, but looser.
  The roof overhangs the drawn lines, lines tend to become thick beams or
  frames, and windows and doors change size.

## Seen, not measured
- At strength 1.0 the prompt is followed loosely: no stone walls or hills, and
  colours land on the wrong objects. Neither planned measure would detect this.
- The cause is unknown: control strength, 4-step sampling, guidance and the
  prompt have not been separated.

## Settings for the sketch measure
Chosen on the three white-on-black Stage 1 images, before any images were
generated from the 30 sketches. Error in pixels; the wrong sketch is a circle.

| Edge settings | Right sketch (seeds 0, 1, 2) | Wrong sketch |
|---|---|---|
| Grey, no blur, Canny 100/200 | 2.1, 2.7, 2.1 | 11.4, 6.8, 23.3 |
| Grey, blur 2, Canny 100/200 | 4.8, 44.3, 10.4 | 25.0, 43.1, 25.1 |
| **Colour, blur 3, Canny 50/100 (used)** | 2.1, 2.2, 2.0 | 24.7, 22.0, 24.3 |

Known weakness: coarse texture still fools it. A patch of hedge with no house
in it scores 1.8, as good as a real match. The wrong-sketch baseline is what
shows when this happens.
