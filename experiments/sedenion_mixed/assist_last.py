"""Finish the split motion candidate while earlier jobs are still running."""

import train

if __name__ == "__main__":
    train.JOBS = [("split", "motion", 3)]
    train.run(0, 1)
