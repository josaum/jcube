"""Help late motion jobs while the primary queue works on earlier seeds."""

import train

if __name__ == "__main__":
    train.JOBS = [
        job for job in reversed(train.JOBS) if job[1] == "motion" and job[2] == 3 and job[0] in ("static", "random")
    ]
    train.run(0, 1)
