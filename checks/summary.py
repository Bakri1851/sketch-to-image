"""Test summarise on a tiny table that can be worked out by hand.

Run from the project folder:  python -m checks.summary
"""
import numpy as np
import pandas as pd

from src.summary import summarise

IMAGES = pd.DataFrame({
    "strength": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    "right": [10.0, 20.0, 30.0, 2.0, 4.0, np.nan],
    "wrong": [12.0, 18.0, 30.0, 30.0, 40.0, np.nan],
})
VARIETIES = pd.DataFrame({"strength": [0.0, 0.0, 1.0, 1.0], "variety": [0.7, 0.9, 0.2, 0.4]})
EXPECTED = {
    "right": {0.0: 20, 1.0: 3},
    "wrong": {0.0: 20, 1.0: 35},
    "variety": {0.0: 0.8, 1.0: 0.3},
    "missing": {0.0: 0, 1.0: 1},
}


def main():
    table = summarise(IMAGES, VARIETIES)
    print(table, "\n")
    for column, answers in EXPECTED.items():
        got = {s: table.loc[s, column] for s in answers} if column in table else None
        passed = got is not None and all(np.isclose(got[s], v) for s, v in answers.items())
        print(f"{'PASS' if passed else 'FAIL'}  {column}: expected {list(answers.values())}")


if __name__ == "__main__":
    main()
