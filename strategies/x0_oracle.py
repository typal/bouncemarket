"""Physics-free outcome predictor: lookup of recorded rounds, no simulation.

predict(x0) -> (side, prob)
    Kernel vote over recorded rounds with similar x0. The drop is chaotic (a 0.1 px
    change of x0 flips the outcome after the first pin hits), so this is only
    informative for (near-)exact repeats of an x0 and otherwise falls back to the prior.
predict_prefix(positions) -> (side, prob)
    positions: {frame: [x, y]} (str or int keys, as streamed). kNN over recorded
    ball states (x, y, vx, vy) taken at any frame of any recorded round; each
    neighbour votes with its round's outcome.

`python3 strategies/x0_oracle.py --eval [rounds.jsonl]` prints diagnostics.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "data", "rounds.jsonl")
SIDES = ("left", "right")


def load_rounds(path=DEFAULT, limit=None):
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            pos = r["positions"]
            n = len(pos)
            tr = [tuple(pos[str(i)]) for i in range(n) if str(i) in pos]
            if len(tr) != n or r["outcome"] not in SIDES:
                continue
            out.append((tr[0][0], 1 if r["outcome"] == "left" else 0, tr))
            if limit and len(out) >= limit:
                break
    return out


def _vote(pl):
    """pl = P(left) -> (side, prob of that side)."""
    return ("left", pl) if pl >= 0.5 else ("right", 1 - pl)


class Oracle:
    # x0 kernel: Gaussian bandwidth in px, Laplace prior mass (in units of kernel weight)
    H = 0.1
    X0_PRIOR = 0.5
    # prefix kNN: state scaling (px, px, px/frame, px/frame), neighbours, prior mass
    SCALE = (6.0, 6.0, 0.6, 0.6)
    K = 15
    PREFIX_PRIOR = 1.0
    YBAND = 12.0

    def __init__(self, rounds):
        self.rounds = rounds
        self.x0 = [r[0] for r in rounds]
        self.y_left = [r[1] for r in rounds]
        self.bins = {}  # y-bin -> list of (x, y, vx, vy, left)
        for _, left, tr in rounds:
            for f in range(3, len(tr), 2):
                x, y = tr[f]
                if y < 60:
                    continue  # free fall region: carries no information beyond x0
                px, py = tr[f - 2]
                self.bins.setdefault(int(y // self.YBAND), []).append(
                    (x, y, (x - px) / 2, (y - py) / 2, left))

    # ---- x0 lookup
    def p_left_x0(self, x0):
        num = den = 0.0
        for xi, li in zip(self.x0, self.y_left):
            d = (xi - x0) / self.H
            if d * d > 16:
                continue
            w = math.exp(-0.5 * d * d)
            num += w * li
            den += w
        return (num + 0.5 * self.X0_PRIOR) / (den + self.X0_PRIOR)

    def predict(self, x0):
        return _vote(self.p_left_x0(x0))

    # ---- prefix lookup
    def p_left_prefix(self, positions):
        pos = {int(k): v for k, v in positions.items()}
        f = max(pos)
        if f < 2 or f - 2 not in pos:
            return self.p_left_x0(pos[0][0]) if 0 in pos else 0.5
        x, y = pos[f]
        px, py = pos[f - 2]
        s = (x, y, (x - px) / 2, (y - py) / 2)
        if y < 60:  # free fall: only x0 matters
            return self.p_left_x0(pos[0][0])
        b = int(y // self.YBAND)
        cands = self.bins.get(b, []) + self.bins.get(b - 1, []) + self.bins.get(b + 1, [])
        sc = self.SCALE
        scored = []
        for c in cands:
            d = sum(((c[i] - s[i]) / sc[i]) ** 2 for i in range(4))
            scored.append((d, c[4]))
        scored.sort()
        num = den = 0.0
        for d, left in scored[: self.K]:
            w = math.exp(-0.5 * d)
            num += w * left
            den += w
        return (num + 0.5 * self.PREFIX_PRIOR) / (den + self.PREFIX_PRIOR)

    def predict_prefix(self, positions):
        return _vote(self.p_left_prefix(positions))


_default = None


def _get():
    global _default
    if _default is None:
        _default = Oracle(load_rounds())
    return _default


def predict(x0):
    return _get().predict(x0)


def predict_prefix(positions):
    return _get().predict_prefix(positions)


# ------------------------------------------------------------------ evaluation
def _score(pairs):
    """pairs: [(p_left, left)] -> (acc, logloss, n)."""
    if not pairs:
        return float("nan"), float("nan"), 0
    acc = sum((p >= 0.5) == bool(l) for p, l in pairs) / len(pairs)
    ll = -sum(math.log(min(max(p if l else 1 - p, 1e-3), 1 - 1e-3)) for p, l in pairs) / len(pairs)
    return acc, ll, len(pairs)


def determinism(rounds):
    print("== determinism / resolution")
    xs = sorted(r[0] for r in rounds)
    print("x0 range %.1f..%.1f, n=%d, distinct=%d, on 0.1 grid: %s" % (
        xs[0], xs[-1], len(xs), len(set(xs)), all(abs(x * 10 - round(x * 10)) < 1e-6 for x in xs)))
    print("x0 histogram (40px bins):", [sum(1 for x in xs if lo <= x < lo + 40) for lo in range(0, 400, 40)])
    grid = round((xs[-1] - xs[0]) * 10) + 1
    print("grid cells in observed range: %d; expected exact-repeat coverage after N rounds "
          "(uniform draw, 1-exp(-N/cells)): %s" % (grid, "  ".join(
              "N=%d:%.0f%%" % (n, 100 * (1 - math.exp(-n / grid))) for n in (500, 1000, 2500, 5000, 10000, 20000))))
    pairs = [(a, b) for i, a in enumerate(rounds) for b in rounds[i + 1:] if abs(a[0] - b[0]) <= 0.31]
    print("pairs with |dx0|<=0.3: %d (exact duplicates: %d)" % (
        len(pairs), sum(1 for a, b in pairs if a[0] == b[0])))
    for a, b in sorted(pairs, key=lambda p: abs(p[0][0] - p[1][0])):
        n = min(len(a[2]), len(b[2]))
        div = next((f for f in range(n) if abs(a[2][f][0] - b[2][f][0]) > 1.0
                    or abs(a[2][f][1] - b[2][f][1]) > 1.0), None)
        div10 = next((f for f in range(n) if abs(a[2][f][0] - b[2][f][0]) > 20.0), None)
        print("  x0 %.1f vs %.1f  outcome %s/%s  first>1px frame %s  first>20px frame %s  same=%s" % (
            a[0], b[0], SIDES[1 - a[1]], SIDES[1 - b[1]], div, div10, a[1] == b[1]))


def eval_x0(rounds, split):
    train, test = rounds[:split], rounds[split:]
    o = Oracle(train)
    print("== x0 lookup  (train first %d, test last %d)" % (len(train), len(test)))
    pairs = [(o.p_left_x0(x0), l) for x0, l, _ in test]
    a, ll, n = _score(pairs)
    print("  holdout acc %.3f logloss %.3f (chance 0.500 / 0.693)" % (a, ll))
    base = sum(l for _, l, _ in train) / len(train)
    print("  prior-only (train left-rate %.2f) acc %.3f" % (
        base, sum((base >= .5) == bool(l) for _, l, _ in test) / len(test)))
    for half in (None, "x0<200", "x0>=200"):
        sub = [(p, l) for p, (x0, l, _) in zip((p for p, _ in pairs), test)
               if half is None or (x0 < 200) == (half == "x0<200")]
        print("  %-8s acc %.3f n=%d" % (half or "all", _score(sub)[0], len(sub)))
    print("  learning curve (test fixed):")
    for n in sorted({5, 10, 20, 30, 50, 100, 200, 400, 800, 1600, 3200, 6400, split}):
        if n > split:
            continue
        oo = Oracle(train[-n:])
        a, ll, _ = _score([(oo.p_left_x0(x0), l) for x0, l, _ in test])
        print("    train n=%-5d acc %.3f logloss %.3f" % (n, a, ll))


def eval_prefix(rounds, split):
    train, test = rounds[:split], rounds[split:]
    o = Oracle(train)
    print("== prefix kNN (train %d, test %d); known-up-to frame g, acc by g" % (len(train), len(test)))
    for g in (1, 30, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600):
        pairs = []
        ys = []
        for _, l, tr in test:
            if len(tr) <= g + 20:
                continue
            pre = {i: list(tr[i]) for i in range(g + 1)}
            pairs.append((o.p_left_prefix(pre), l))
            ys.append(tr[g][1])
        a, ll, n = _score(pairs)
        print("  g=%-4d n=%-3d mean_y %5.0f acc %.3f logloss %.3f" % (g, n, sum(ys) / max(n, 1), a, ll))
    print("  prefix ending at first frame with ball y>=thr:")
    for thr in (150, 250, 350, 450, 495):
        pairs = []
        for _, l, tr in test:
            g = next((i for i, p in enumerate(tr) if p[1] >= thr), None)
            if g is None or g < 3:
                continue
            pairs.append((o.p_left_prefix({i: list(tr[i]) for i in range(g + 1)}), l))
        a, ll, n = _score(pairs)
        print("    first frame y>=%d: n=%d acc %.3f logloss %.3f" % (thr, n, a, ll))
    print("  prefix learning curve at y>=350:")
    for n in sorted({5, 10, 20, 30, 50, 100, 200, 400, 800, 1600, 3200, split}):
        if n > split:
            continue
        oo = Oracle(train[-n:])
        pairs = []
        for _, l, tr in test:
            g = next((i for i, p in enumerate(tr) if p[1] >= 350), None)
            if g is not None:
                pairs.append((oo.p_left_prefix({i: list(tr[i]) for i in range(g + 1)}), l))
        a, ll, _ = _score(pairs)
        print("    train n=%-5d acc %.3f logloss %.3f" % (n, a, ll))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else DEFAULT
    rounds = load_rounds(path)
    print("rounds used: %d (%s)" % (len(rounds), path))
    split = int(len(rounds) * 0.7)
    determinism(rounds)
    eval_x0(rounds, split)
    eval_prefix(rounds, split)


if __name__ == "__main__":
    main()
