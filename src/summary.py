"""Average the scores at each control strength."""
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
    # 1. Average right and wrong at each strength.

  
    # 2. Average variety at each strength, from the other table.

    # 3. Count the missing scores at each strength. Averages skip nan without
    #    telling you, so this is how you find out.

    # 4. Put the four columns into one table and return it.

    raise NotImplementedError("Bakri writes this")
