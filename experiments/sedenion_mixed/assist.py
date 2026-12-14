"""Help the longer motion-loss queue while retaining the locked training code."""

import train

if __name__ == "__main__":
    # The primary worker starts at seed zero and advances in order. Work on
    # seed four backward while seeds one through three remain as a buffer.
    train.JOBS = [job for job in reversed(train.JOBS) if job[1] == "motion" and job[2] == 4]
    train.run(0, 1)
