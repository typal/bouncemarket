"""Lookahead: call the landing side from the positions revealed so far, buy if cost < prob.

A predictor is `predict(obs) -> p_left in [0, 1] or None` (None = no call). Register new ones
(physics sim, x0 oracle, ...) in PREDICTORS; `--param predictor=<name>` selects it. obs.positions
holds every position revealed so far (the last one is ~13 frames ahead of obs.frame).

The strategy calibrates the predictor on the train rounds (fit): empirical accuracy of
"side = p_left > .5" per bucket of the y of the last revealed position, Laplace-smoothed. It
then buys the predicted side when  acc[bucket] - cost[side] >= margin.

params
  predictor  name in PREDICTORS ("ballistic": free fall + wall bounces, no pins;
             "sim": sim.Sim pin physics from the last two revealed positions)
  margin     min (calibrated prob - cost) per share
  agree      1: also require the market price to favour the predicted side
  n, max_total  shares per order / cap per round
  ymin       ignore messages whose last revealed y is below this
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sim as simmod  # noqa: E402

YEDGES = (0, 100, 200, 300, 380, 440, 480, 500, 1e9)
_cache = {}
_sim = None


def _bucket(y):
    for k in range(len(YEDGES) - 1):
        if y < YEDGES[k + 1]:
            return k
    return len(YEDGES) - 2


def _state(obs):
    pos = obs.positions
    if len(pos) < 2:
        return None
    (x0, y0), (x1, y1) = pos[-2], pos[-1]
    return (x1, y1, x1 - x0, y1 - y0)


def predict_ballistic(obs):
    st = _state(obs)
    if st is None:
        return None
    b = obs.board
    x, y, vx, vy = st
    key = ("ball", round(x, 1), round(y, 1), round(vx, 1), round(vy, 1))
    if key in _cache:
        return _cache[key]
    w, h, slant, top, r = b["width"], b["height"], b["wall_slant"], b["last_row_y"], b["ball_r"]
    for _ in range(3000):
        vy += simmod.GRAVITY
        x += vx
        y += vy
        lo, hi = slant * y / h + r, w - slant * y / h - r
        if x < lo:
            x, vx = 2 * lo - x, -vx * 0.5
        elif x > hi:
            x, vx = 2 * hi - x, -vx * 0.5
        if y >= top:
            break
    out = 1.0 if x < w / 2 else 0.0
    _cache[key] = out
    return out


def predict_sim(obs):
    global _sim
    st = _state(obs)
    if st is None:
        return None
    key = ("sim", round(st[0], 1), round(st[1], 1), round(st[2], 1), round(st[3], 1))
    if key in _cache:
        return _cache[key]
    if _sim is None:
        _sim = simmod.Sim(obs.board)
    out = 1.0 if _sim.landing(st) == "left" else 0.0
    _cache[key] = out
    return out


PREDICTORS = {"ballistic": predict_ballistic, "sim": predict_sim}


class Strategy:
    GRID = {"predictor": ["ballistic", "sim"], "margin": [0.02, 0.05, 0.1, 0.2], "agree": [0, 1],
            "ymin": [0, 300, 440], "n": [3]}

    def __init__(self, predictor="sim", margin=0.05, agree=0, n=3, max_total=6, ymin=0):
        self.predict = PREDICTORS[predictor]
        self.margin, self.agree, self.n, self.max_total, self.ymin = margin, int(agree), int(n), int(max_total), ymin
        self.acc = {}

    def fit(self, train_rounds, board):
        from backtest import Obs

        stats = {}
        for rnd in train_rounds:
            for m in rnd["msgs"]:
                if not m["betting_open"]:
                    continue
                o = Obs()
                o.board = board
                o.positions = rnd["positions"][: m["first_position"] + m["n"]]
                p = self.predict(o)
                if p is None or p == 0.5:
                    continue
                side = "left" if p > 0.5 else "right"
                h, n = stats.get(_bucket(o.positions[-1][1]), (0, 0))
                stats[_bucket(o.positions[-1][1])] = (h + (side == rnd["outcome"]), n + 1)
        self.acc = {k: (h + 1) / (n + 2) for k, (h, n) in stats.items()}

    def begin_round(self, board):
        pass

    def on_message(self, obs):
        held = sum(obs.shares.values()) + sum(obs.pending.values())
        if held >= self.max_total or not obs.positions or obs.positions[-1][1] < self.ymin:
            return []
        p = self.predict(obs)
        if p is None or p == 0.5:
            return []
        side = "left" if p > 0.5 else "right"
        q = self.acc.get(_bucket(obs.positions[-1][1]), 0.5)
        if self.agree and obs.prices[side] < 0.5:
            return []
        other = "right" if side == "left" else "left"
        if obs.shares[other] or obs.pending[other]:
            return []
        if q - obs.costs[side] < self.margin:
            return []
        return [(side, min(self.n, self.max_total - held))]


def diagnose(rounds_file="data/rounds.jsonl", max_rounds=None):
    """Per y bucket: predictor accuracy vs market price-side accuracy at the same messages."""
    from backtest import Obs, load_rounds

    board = json.load(open("data/board.json"))
    rounds = load_rounds(rounds_file, max_rounds)
    print(f"rounds={len(rounds)}; y bucket | n | " + " | ".join(PREDICTORS) + " | market | mean cost of market side")
    rows = {}
    for rnd in rounds:
        for m in rnd["msgs"]:
            if not m["betting_open"]:
                continue
            o = Obs()
            o.board = board
            o.positions = rnd["positions"][: m["first_position"] + m["n"]]
            k = _bucket(o.positions[-1][1])
            row = rows.setdefault(k, {"n": 0, "mkt": 0, "mn": 0, "cost": 0.0, **{p: 0 for p in PREDICTORS}})
            row["n"] += 1
            for name, fn in PREDICTORS.items():
                p = fn(o)
                row[name] += p is not None and (("left" if p > .5 else "right") == rnd["outcome"])
            pl = m["prices"]["left"]
            if abs(pl - .5) > 0.005:
                s = "left" if pl > .5 else "right"
                row["mn"] += 1
                row["mkt"] += s == rnd["outcome"]
                row["cost"] += m["costs"][s]
    for k in sorted(rows):
        r = rows[k]
        print(f"  y<{YEDGES[k + 1]:<6g} {r['n']:5d}  " + "  ".join(f"{r[p] / r['n']:.2f}" for p in PREDICTORS)
              + f"  {r['mkt'] / max(r['mn'], 1):.2f}  {r['cost'] / max(r['mn'], 1):.3f}")


if __name__ == "__main__":
    diagnose(*(sys.argv[1:2] or ["data/rounds.jsonl"]))
