"""Follow informed flow: buy the side the price moves toward.

params
  mode     "level": signal when a side's price >= thr (0.5 < thr < 1);
           "delta": signal when the side's price rose >= thr over the last `lookback` msgs
  thr      price level (level mode) / price rise (delta mode) that triggers
  fmin,fmax  only act when fmin <= frame <= fmax
  maxcost  never pay more than this per share
  n        shares per order; max_total  cap on shares per round (own + pending)
"""


class Strategy:
    GRID = [
        {"mode": ["level"], "thr": [0.6, 0.7, 0.8, 0.9], "fmin": [0, 120, 200], "fmax": [150, 300, 2000],
         "maxcost": [0.8, 0.9, 0.97], "n": [3]},
        {"mode": ["delta"], "thr": [0.15, 0.25, 0.4], "lookback": [1, 2], "fmin": [0, 120, 200],
         "fmax": [150, 300, 2000], "maxcost": [0.8, 0.9, 0.97], "n": [3]},
    ]

    def __init__(self, mode="level", thr=0.8, fmin=0, fmax=2000, maxcost=0.95, n=3, max_total=6, lookback=1):
        self.mode, self.thr, self.fmin, self.fmax = mode, thr, fmin, fmax
        self.maxcost, self.n, self.max_total, self.lookback = maxcost, int(n), int(max_total), int(lookback)

    def begin_round(self, board):
        pass

    def on_message(self, obs):
        if not (self.fmin <= obs.frame <= self.fmax):
            return []
        held = sum(obs.shares.values()) + sum(obs.pending.values())
        if held >= self.max_total:
            return []
        side = None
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
