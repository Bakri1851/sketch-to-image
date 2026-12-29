"""Average the scores at each control strength.

Run from the project folder, after src.score:  python -m src.summary
"""
import pandas as pd


def summarise(images, varieties):
    """One row per control strength.

    images:    table with a row per image. Columns include strength, right, wrong.
               right and wrong are sketch errors, against the right and wrong sketch.
    varieties: table with a row per sketch and strength. Columns include
               strength, variety.
    Returns a table indexed by strength, with columns:
      right, wrong, variety   the averages at that strength
      missing                 how many images had no score (right is nan)
    """
    # Average right and wrong at each strength.
    table = images.groupby("strength")[["right", "wrong"]].mean()

    # Average variety, from the other table. Both are indexed by strength, so
    # pandas matches the rows up.
    table["variety"] = varieties.groupby("strength")["variety"].mean()

    # Averages skip nan without telling you, so count them. True adds up as 1.
    table["missing"] = images["right"].isna().groupby(images["strength"]).sum()
    return table


if __name__ == "__main__":
    table = summarise(pd.read_csv("results/image_scores.csv"), pd.read_csv("results/variety.csv"))
    table.to_csv("results/summary.csv")
    print(table.round(3))
