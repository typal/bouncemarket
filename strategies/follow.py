"""Follow informed flow: buy the side the price moves toward.

params
  mode     "level": signal when a side's price >= thr (0.5 < thr < 1);
           "delta": signal when the side's price rose >= thr over the last `lookback` msgs
  thr      price level (level mode) / price rise (delta mode) that triggers
  fmin,fmax  only act when fmin <= frame <= fmax
           "calib": ignore direction: learn on the train rounds the win rate of a side per price bin
                    (shrunk toward the bin's mean price with strength `prior` msgs) and buy any
                    side whose learned win rate - cost >= margin (this is what finds "fade")
  maxcost  never pay more than this per share
  margin, prior, fmin/fmax  calib mode only (frame window applies to buying; learning uses it too)
  n        shares per order; max_total  cap on shares per round (own + pending)
"""


BINS = 10


def _bin(p):
    return min(int(p * BINS), BINS - 1)


class Strategy:
    GRID = [
        {"mode": ["level"], "thr": [0.6, 0.7, 0.8, 0.9], "fmin": [0, 120, 200], "fmax": [150, 300, 2000],
         "maxcost": [0.8, 0.9, 0.97], "n": [3]},
        {"mode": ["delta"], "thr": [0.15, 0.25, 0.4], "lookback": [1, 2], "fmin": [0, 120, 200],
         "fmax": [150, 300, 2000], "maxcost": [0.8, 0.9, 0.97], "n": [3]},
        {"mode": ["calib"], "margin": [0.03, 0.06, 0.1, 0.15], "prior": [5, 20, 60], "fmin": [0, 60],
         "fmax": [120, 200, 300, 2000], "maxcost": [0.97], "n": [3]},
    ]

    def __init__(self, mode="level", thr=0.8, fmin=0, fmax=2000, maxcost=0.95, n=3, max_total=6, lookback=1,
                 margin=0.05, prior=20):
        self.margin, self.prior, self.rate = margin, prior, {}
        self.mode, self.thr, self.fmin, self.fmax = mode, thr, fmin, fmax
        self.maxcost, self.n, self.max_total, self.lookback = maxcost, int(n), int(max_total), int(lookback)

    def fit(self, train_rounds, board):
        stats = {}
        for rnd in train_rounds:
            for m in rnd["msgs"]:
                if not (m["betting_open"] and self.fmin <= m["frame"] <= self.fmax):
                    continue
                for side in ("left", "right"):
                    k = _bin(m["prices"][side])
                    w, n, ps = stats.get(k, (0, 0, 0.0))
                    stats[k] = (w + (side == rnd["outcome"]), n + 1, ps + m["prices"][side])
        self.rate = {k: (w + self.prior * ps / n) / (n + self.prior) for k, (w, n, ps) in stats.items()}

    def begin_round(self, board):
        pass

    def on_message(self, obs):
        if not (self.fmin <= obs.frame <= self.fmax):
            return []
        held = sum(obs.shares.values()) + sum(obs.pending.values())
        if held >= self.max_total:
            return []
        side = None
        if self.mode == "calib":
            best = self.margin
            for sd in ("left", "right"):
                edge = self.rate.get(_bin(obs.prices[sd]), obs.prices[sd]) - obs.costs[sd]
                if edge >= best and obs.costs[sd] <= self.maxcost:
                    best, side = edge, sd
            if side is None:
                return []
            return [(side, min(self.n, self.max_total - held))]
        if self.mode == "level":
            if obs.prices["left"] >= self.thr:
                side = "left"
            elif obs.prices["right"] >= self.thr:
                side = "right"
        else:
            if len(obs.history) >= self.lookback:
                prev = obs.history[-self.lookback][1]
                d = obs.prices["left"] - prev
                if d >= self.thr:
                    side = "left"
                elif -d >= self.thr:
                    side = "right"
        if side is None or obs.costs[side] > self.maxcost:
            return []
        # never buy against our own existing position
        other = "right" if side == "left" else "left"
        if obs.shares[other] or obs.pending[other]:
            return []
        return [(side, min(self.n, self.max_total - held))]
