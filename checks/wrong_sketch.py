"""Score images against a mismatched sketch.

Run from the project folder, after src.score:  python -m checks.wrong_sketch
Prints how often an image is closer to its own sketch than to the wrong one.
At strength 0 this should be not far from half. Higher up it should be near 1.
"""
import pandas as pd


def main():
    scores = pd.read_csv("results/image_scores.csv")
    closer = scores["right"] < scores["wrong"]
    for strength, share in closer.groupby(scores["strength"]).mean().items():
        print(f"Strength {strength:g}: closer to its own sketch in {share:.0%} of images")


if __name__ == "__main__":
    main()
