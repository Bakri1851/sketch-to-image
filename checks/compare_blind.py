"""Does sketch_error agree with the blind check?

Run from the project folder, after src.score:  python -m checks.compare_blind
Agreement: pick a random "yes" image and a random "no" image. How often does
the "yes" one have the lower error? 0.5 is a coin toss, 1.0 is perfect.
"""
import pandas as pd


def agreement(table):
    yes = table.loc[table["follows"] == "yes", "right"]
    no = table.loc[table["follows"] == "no", "right"]
    return sum((yes < n).sum() + 0.5 * (yes == n).sum() for n in no) / (len(yes) * len(no))


def main():
    scores = pd.read_csv("results/image_scores.csv")
    for number, path in enumerate(["results/blind_check.csv", "results/blind_check_2.csv"], 1):
        table = pd.read_csv(path)[["file", "follows"]].merge(scores, on="file")
        # One strength alone is the harder test: strength cannot do the work.
        close = table[table["strength"] == 0.25]
        print(f"Round {number}: {(table['follows'] == 'yes').sum()} yes, {(table['follows'] == 'no').sum()} no")
        print(f"  Agreement, all {len(table)} images: {agreement(table):.2f}")
        print(f"  Agreement, only the {len(close)} at strength 0.25: {agreement(close):.2f}")


if __name__ == "__main__":
    main()
