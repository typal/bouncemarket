"""Offline benchmark: how well sim.Sim reproduces recorded bouncemarket drops.

Reads frozen fixtures (data/fixtures.jsonl, written once from record.py output) and
data/board.json. No network. Prints METRIC lines:
  match_frac   mean fraction of each recorded trajectory reproduced from frame 0
               (x0, 0, 0, 0) before the first frame off by more than TOL px (primary)
  side_acc     landing side predicted from frame 0 alone == recorded outcome
  resync_acc   landing side predicted from the state at 25/50/75% of the drop
  err60        mean max position error over the first 60 frames after first contact
  sim_s        wall time of the whole benchmark
"""
import json
import sys
import time

from sim import Sim

TOL = 0.15  # positions are rounded to 0.1 px


def load(path):
    rounds = []
    for line in open(path):
        r = json.loads(line)
        r["positions"] = {int(k): v for k, v in r["positions"].items()}
        rounds.append(r)
    return rounds


def main():
    t0 = time.perf_counter()
    board = json.load(open("data/board.json"))
    rounds = load("data/fixtures.jsonl")
    if len(rounds) < 40:
        sys.exit(f"need >= 40 fixture rounds, have {len(rounds)}")
    sim = Sim(board)
    match, side_hits, resync_hits, resync_n, err60 = 0.0, 0, 0, 0, 0.0
    for r in rounds:
        pos = r["positions"]
        last = max(pos)
        x0, y0 = pos[0]
        traj = sim.run((x0, y0, 0.0, 0.0), last)
        frames = [f for f in sorted(pos) if f >= 1]
        good = 0
        for f in frames:
            px, py = traj[f - 1]
            if abs(px - pos[f][0]) > TOL or abs(py - pos[f][1]) > TOL:
                break
            good += 1
        match += good / len(frames)
        # Error growth right after the ball first deviates from free fall (first pin contact).
        first_contact = next((f for f in frames if abs(pos[f][0] - x0) > 0.05), frames[-1])
        window = [f for f in frames if first_contact <= f < first_contact + 60]
        err60 += max((max(abs(traj[f - 1][0] - pos[f][0]), abs(traj[f - 1][1] - pos[f][1])) for f in window), default=0.0)
        side_hits += sim.landing((x0, y0, 0.0, 0.0)) == r["outcome"]
        for q in (0.25, 0.5, 0.75):
            k = int(last * q)
            if k in pos and k - 1 in pos:
                state = sim.state_from(pos[k - 1], pos[k])
                resync_hits += sim.landing(state) == r["outcome"]
                resync_n += 1
    n = len(rounds)
    print(f"rounds={n}")
    print(f"METRIC match_frac={match / n:.4f}")
    print(f"METRIC side_acc={side_hits / n:.4f}")
    print(f"METRIC resync_acc={resync_hits / max(resync_n, 1):.4f}")
    print(f"METRIC err60={err60 / n:.3f}")
    print(f"METRIC sim_s={time.perf_counter() - t0:.2f}")


if __name__ == "__main__":
    main()
