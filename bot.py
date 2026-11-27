"""Live bouncemarket trader. Dry-run by default: prints the orders it would place (frame-timed), buys nothing.

  python3 bot.py                                  # dry-run, 2 rounds, trivial follow-the-market predictor
  python3 bot.py --live --player-id <uuid> ...    # real buys, 1 share per POST, concurrent keep-alive connections

Predictor plug-in: `--predictor module:function`; function(obs) -> (side, prob) or None, called on every game message while
betting is open. prob = P(side lands). obs keys: x0, positions {frame:(x,y)}, frame (est. server frame now), last_revealed,
prices, costs, betting_open, points, shares, d (est. net-share state incl. our unconfirmed orders), rtt, round_id, t.
Sizing: buy 1-share orders while prob - marginal LMSR cost (b=7, from the state d incl. our own earlier orders) > --margin.
"""
import http.client
import json
import queue
import threading
import time
import uuid

HOST = "bouncemarket.minhanhday.com"


class Http:
    """Pool of keep-alive HTTPS connections; post() is thread-safe and reconnects on failure."""

    def __init__(self, n=4):
        self.pool = queue.LifoQueue()
        for _ in range(n):
            self.pool.put(None)

    def _connect(self):
        c = http.client.HTTPSConnection(HOST, timeout=10)
        c.connect()
        return c

    def warm(self):
        """Open every pooled connection now, so the first buys do not pay TLS setup."""
        conns = [self.pool.get() for _ in range(self.pool.qsize())]
        for c in conns:
            self.pool.put(c or self._connect())

    def ping(self):
        """GET /board on every idle pooled connection so none is closed for idleness right before a drop."""
        conns = []
        while True:
            try:
                conns.append(self.pool.get_nowait())
            except queue.Empty:
                break
        for i, c in enumerate(conns):
            try:
                if c is None:
                    c = self._connect()
                c.request("GET", "/board")
                c.getresponse().read()
            except (OSError, http.client.HTTPException):
                c = None
            conns[i] = c
        for c in conns:
            self.pool.put(c)

    def post(self, path, body):
        """-> (status, json|text, t_send, t_recv); status 0 on transport error."""
        c = self.pool.get()
        try:
            for attempt in (0, 1):
                try:
                    if c is None:
                        c = self._connect()
                    t0 = time.time()
                    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                    r = c.getresponse()
                    raw = r.read()
                    t1 = time.time()
                    try:
                        data = json.loads(raw)
                    except ValueError:
                        data = raw.decode(errors="replace")
                    return r.status, data, t0, t1
                except (OSError, http.client.HTTPException) as e:
                    if c:
                        c.close()
                    c = None
                    if attempt:
                        return 0, str(e), time.time(), time.time()
        finally:
            self.pool.put(c)


class Stream(threading.Thread):
    """SSE /events subscriber; calls on_event(event, data, t_recv) from its own thread."""

    def __init__(self, player, on_event):
        super().__init__(daemon=True)
        self.player, self.on_event = player, on_event

    def run(self):
        while True:
            try:
                c = http.client.HTTPSConnection(HOST, timeout=30)
                c.request("GET", "/events?player=" + self.player, headers={"Accept": "text/event-stream"})
                r = c.getresponse()
                ev = None
                while True:
                    line = r.fp.readline()
                    if not line:
                        break
                    line = line.decode().rstrip("\n")
                    if line.startswith("event:"):
                        ev = line[6:].strip()
                    elif line.startswith("data:"):
                        t = time.time()
                        self.on_event(ev, json.loads(line[5:]), t)
            except (OSError, http.client.HTTPException, ValueError):
                pass
            time.sleep(1)


# ---------------------------------------------------------------- AMM model (measured, see probe_amm.py)
# The market is an LMSR with b=7 shared by all players and reset to 0.5/0.5 each round. State is the integer
# d = q_left - q_right; price_left = sigmoid(d/b). One more share on a side costs b*ln(1+p*(e^(1/b)-1)), cents-rounded.
import argparse
import concurrent.futures as cf
import importlib
import math
import os
import sys

B = 7.0
DEFAULT_RTT = 0.195  # measured: median 197 ms, min 183 ms, p90 ~320 ms, from this host


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def d_from_price(p_left):
    """Nearest integer net-share state for a (2-decimal) left price."""
    p = min(max(p_left, 0.005), 0.995)
    return round(B * math.log(p / (1 - p)))


def share_cost(p_side):
    """Charge for one more share on a side currently priced p_side (rounded to cents like the server)."""
    return round(B * math.log(1 + p_side * (math.exp(1 / B) - 1)), 2)


def plan_buys(d, side, prob, margin, budget, max_n):
    """Ladder of per-share costs to buy on `side` from state d while prob - cost - margin > 0 and the budget allows."""
    sgn = 1 if side == "left" else -1
    costs, spent = [], 0.0
    for k in range(max_n):
        p_side = sigmoid(sgn * (d + sgn * k) / B)
        c = share_cost(p_side)
        if prob - c - margin <= 0 or spent + c > budget:
            break
        costs.append(c)
        spent += c
    return costs


# ---------------------------------------------------------------- predictors: predictor(obs) -> (side, prob) | None
def follow_market(obs):
    """Trivial demo predictor: back the side the market favours, believing it is `follow_edge` likelier than priced."""
    pl = obs["prices"]["left"]
    if pl == 0.5:
        return None
    side = "left" if pl > 0.5 else "right"
    return side, min(0.99, obs["prices"][side] + follow_market.edge)


follow_market.edge = 0.08


def load_predictor(spec):
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn)


# ---------------------------------------------------------------- the trader
class Trader:
    def __init__(self, a, predictor):
        self.a, self.predictor = a, predictor
        self.live = a.live
        self.q = queue.Queue()
        self.http = Http(a.conns)
        self.rtt = DEFAULT_RTT
        self.points = a.bankroll if not self.live else None
        self.shares = {"left": 0, "right": 0}
        self.in_round = False
        self.rounds_done = 0
        self.round_id = 0
        self.last_bucket = None
        self.t_start = time.time()
        self.logf = open(a.log, "a") if a.log else None
        self.ex = cf.ThreadPoolExecutor(a.conns)

    # -- output
    def out(self, msg, **rec):
        t = time.time()
        print("%8.3f %s" % (t - self.t_start, msg), flush=True)
        if self.logf:
            self.logf.write(json.dumps({"t": t, "msg": msg, **rec}, separators=(",", ":")) + "\n")
            self.logf.flush()

    # -- round state
    def new_round(self, g, t):
        self.round_id += 1
        self.in_round = True
        self.pos = {}
        self.t0 = None
        self.partial = g.get("first_position", 0) > 1 and g.get("frame", 0) > 6
        self.orders = []  # dicts: side, t_send, arrive (est server-clock time), done, cost
        self.anchor = None  # (server_time, d)
        self.pred = None
        self.n_orders = 0
        self.spent_sim = 0.0
        self.shares = {"left": 0, "right": 0}
        self.round_points0 = self.points
        self.pts_by_n = {0: self.points}
        self.last_eval_msg = -1
        self.out("R%d start%s points=%s" % (self.round_id, " (joined mid-round, not trading)" if self.partial else "", self.points))

    def est_frame(self, t=None):
        return None if self.t0 is None else ((t or time.time()) - self.t0) * 60

    def server_time(self, t_recv):
        return t_recv - self.rtt / 2  # SSE/response data describes the server ~half an RTT before we saw it

    def eff_d(self):
        """Best estimate of the server's state d, including our own orders that cannot be in the anchor yet."""
        if self.anchor is None:
            return None
        s_a, d = self.anchor
        for o in self.orders:
            if o["arrive"] > s_a or not self.live:
                d += 1 if o["side"] == "left" else -1
        return d

    # -- event handling
    def on_sse(self, ev, d, t):
        if ev == "me":
            if self.live:
                self.points = d["points"]
                if self.in_round:
                    self.shares = d["shares"]
            return
        if ev != "game":
            return
        if not d.get("dropping"):
            if self.in_round:
                self.end_round(d, t)
            elif self.live and d.get("seconds_to_drop", 9) < 4.5:
                self.keepalive()
            return
        if not self.in_round:
            self.new_round(d, t)
        for i, p in enumerate(d.get("positions", [])):
            self.pos[d["first_position"] + i] = p
        if "frame" in d:
            est = t - d["frame"] / 60.0
            self.t0 = est if self.t0 is None else min(self.t0, est)
        self.anchor_from_prices(d["prices"], t)
        if self.partial or not d["betting_open"]:
            return
        self.evaluate(d, t, predict=True)

    def anchor_from_prices(self, prices, t):
        s = self.server_time(t)
        if self.anchor is None or s >= self.anchor[0]:
            self.anchor = (s, d_from_price(prices["left"]))

    def keepalive(self):
        self.ex.submit(self.http.ping)

    def end_round(self, g, t):
        self.in_round = False
        self.rounds_done += 1
        bucket = g.get("last_bucket")
        if self.live:
            self.out("R%d end: landed %s, orders=%d, points=%s" % (self.round_id, bucket, self.n_orders, self.points))
        else:
            payout = self.shares[bucket] if bucket else 0
            self.points += payout
            self.out("R%d end: landed %s | paper: orders=%d shares L%d/R%d spent %.2f payout %d pnl %+.2f points %.2f"
                     % (self.round_id, bucket, self.n_orders, self.shares["left"], self.shares["right"],
                        self.spent_sim, payout, payout - self.spent_sim, self.points))
        if self.rounds_done >= self.a.rounds:
            self.q.put(("stop",))

    def evaluate(self, g, t, predict):
        frame = self.est_frame(t)
        if predict:
            obs = {
                "x0": self.pos.get(0, (None, None))[0], "positions": self.pos, "frame": frame,
                "last_revealed": max(self.pos) if self.pos else None, "prices": g["prices"], "costs": g["costs"],
                "betting_open": g["betting_open"], "points": self.points, "shares": dict(self.shares),
                "t": t, "round_id": self.round_id, "rtt": self.rtt, "d": self.eff_d(),
            }
            self.pred = self.predictor(obs)
        if not self.pred:
            return
        side, prob = self.pred
        d = self.eff_d()
        spent = self.spent_sim if not self.live else (self.round_points0 - self.points)
        committed = sum(o["cost"] for o in self.orders if not o["done"] and self.live)
        budget = min(self.points - committed, self.a.max_spend_frac * self.round_points0 - spent - committed)
        held = sum(self.shares.values()) + sum(1 for o in self.orders if not o["done"] and self.live)
        n_max = min(self.a.wave, self.a.max_shares - held)
        costs = plan_buys(d, side, prob, self.a.margin, budget, max(n_max, 0))
        if not costs:
            return
        arrive_frame = (frame or 0) + self.rtt * 60
        self.out("R%d f=%.1f BUY %s x%d prob=%.2f d=%+d ladder=%s total~%.2f arrive~f%.0f%s"
                 % (self.round_id, frame or -1, side, len(costs), prob, d, ",".join("%.2f" % c for c in costs),
                    sum(costs), arrive_frame, "" if self.live else " [dry]"),
                 round=self.round_id, frame=frame, side=side, n=len(costs), prob=prob, d=d, costs=costs)
        for c in costs:
            o = {"side": side, "t_send": time.time(), "arrive": time.time() + self.rtt / 2, "done": False, "cost": c}
            self.orders.append(o)
            self.n_orders += 1
            if self.live:
                self.ex.submit(self.send, o)
            else:
                self.spent_sim += c
                self.points -= c
                self.shares[side] += 1

    def send(self, o):
        t_frame = self.est_frame(o["t_send"])
        st, data, t0, t1 = self.http.post("/buy", {"player": self.a.player_id, "side": o["side"], "frame": int(t_frame or 0)})
        self.q.put(("resp", o, st, data, t0, t1))

    def on_resp(self, o, st, data, t0, t1):
        o["done"] = True
        rtt = t1 - t0
        if st == 200:
            self.rtt = 0.8 * self.rtt + 0.2 * rtt
            self.points, self.shares = data["points"], data["shares"]
            n = sum(self.shares.values())
            self.pts_by_n[n] = self.points
            charged = self.pts_by_n[n - 1] - self.points if n - 1 in self.pts_by_n else None
            if charged:  # the charge reveals the server state at arrival: re-anchor on it (state after this buy)
                p_side = (math.exp(charged / B) - 1) / (math.exp(1 / B) - 1)
                d_side = round(B * math.log(min(max(p_side, 0.005), 0.995) / (1 - min(max(p_side, 0.005), 0.995))))
                d_after = (d_side + 1) if o["side"] == "left" else -(d_side + 1)
                if self.anchor is None or t1 - self.rtt / 2 >= self.anchor[0]:
                    self.anchor = (t1 - self.rtt / 2, d_after)
            self.out("R%d f=%.1f FILL %s rtt=%.0fms points=%.2f shares=L%d/R%d planned %.2f charged %s"
                     % (self.round_id, self.est_frame(t1) or -1, o["side"], rtt * 1000, self.points,
                        self.shares["left"], self.shares["right"], o["cost"], "%.2f" % charged if charged else "?"),
                     status=st, rtt=rtt, charged=charged, planned=o["cost"])
        else:
            self.out("R%d f=%.1f REJECT %s status=%s %s rtt=%.0fms" % (self.round_id, self.est_frame(t1) or -1, o["side"], st, data, rtt * 1000), status=st)

    def run(self):
        if self.live:
            self.http.warm()
        Stream(self.a.player_id, lambda ev, d, t: self.q.put(("sse", ev, d, t))).start()
        while True:
            m = self.q.get()
            if m[0] == "stop":
                break
            if m[0] == "sse":
                self.on_sse(*m[1:])
            elif m[0] == "resp":
                self.on_resp(*m[1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="really place buys (needs --player-id); default is dry-run")
    ap.add_argument("--player-id", help="guest/named player uuid; required with --live")
    ap.add_argument("--predictor", default="bot:follow_market", help="module:function, predictor(obs) -> (side, prob)|None")
    ap.add_argument("--margin", type=float, default=0.03, help="require prob - cost > margin (covers latency drift)")
    ap.add_argument("--wave", type=int, default=8, help="max concurrent 1-share buys per decision")
    ap.add_argument("--max-shares", type=int, default=30, help="max shares per round")
    ap.add_argument("--max-spend-frac", type=float, default=0.5, help="max fraction of round-start points spent per round")
    ap.add_argument("--conns", type=int, default=8, help="keep-alive connections = max concurrent POSTs")
    ap.add_argument("--rounds", type=int, default=2, help="stop after this many completed rounds")
    ap.add_argument("--bankroll", type=float, default=10.0, help="dry-run starting points")
    ap.add_argument("--follow-edge", type=float, default=0.08, help="follow_market demo predictor: assumed edge over price")
    ap.add_argument("--log", help="append decisions/fills as JSONL")
    a = ap.parse_args()
    if a.live and not a.player_id:
        ap.error("--live requires --player-id")
    rec = "data/recorder_player_id"
    if a.player_id and os.path.exists(rec) and a.player_id == open(rec).read().strip():
        ap.error("refusing to trade with the recorder's player id")
    if not a.live:
        a.player_id = str(uuid.uuid4())  # dry-run: fresh stream-only guest id, never buys
    follow_market.edge = a.follow_edge
    Trader(a, load_predictor(a.predictor)).run()


if __name__ == "__main__":
    main()
