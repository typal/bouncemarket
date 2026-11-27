"""Live probes of the bouncemarket AMM / API behaviour, with a throwaway guest player.

Usage: python3 probe_amm.py <experiment> [args]   (experiments: see EXPERIMENTS)
Uses data/probe_player_id (a guest id of its own; never the recorder's, never a username).
Everything seen is appended to data/probe_amm_log.jsonl: {"t", "kind", ...} where kind is
"ev" (SSE event), "post" (request/response) or "note".
Buys cost guest points (10 at start); rejected buys are free.
"""
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
import uuid

from bot import Http, Stream

ID_FILE = "data/probe_player_id"
LOG = "data/probe_amm_log.jsonl"
_lock = threading.Lock()


def log(kind, **kw):
    with _lock, open(LOG, "a") as f:
        f.write(json.dumps({"t": time.time(), "kind": kind, **kw}, separators=(",", ":")) + "\n")


def player_id():
    if not os.path.exists(ID_FILE):
        with open(ID_FILE, "w") as f:
            f.write(str(uuid.uuid4()))
    return open(ID_FILE).read().strip()


class Live:
    def __init__(self):
        self.pid = player_id()
        self.game = self.me = None
        self.t_game = 0.0
        self.t0 = None  # estimated wall time of server frame 0 of the current round
        self.cv = threading.Condition()
        self.http = Http(16)
        self.http.warm()
        Stream(self.pid, self.on_event).start()
        self.wait(lambda: self.game and self.me, 15)

    def on_event(self, ev, d, t):
        if ev in ("game", "me"):
            rec = d if ev == "me" else {k: v for k, v in d.items() if k != "positions"}
            if ev == "game":
                rec["npos"] = len(d.get("positions", []))
            log("ev", ev=ev, **{"d": rec, "recv": t})
        with self.cv:
            if ev == "game":
                if d.get("dropping") and "frame" in d:
                    est = t - d["frame"] / 60.0
                    if not self.game or not self.game.get("dropping") or abs(est - (self.t0 or 0)) > 1:
                        self.t0 = est
                    else:
                        self.t0 = min(self.t0, est)
                self.game, self.t_game = d, t
            elif ev == "me":
                self.me = d
            self.cv.notify_all()

    def wait(self, pred, timeout=30):
        end = time.time() + timeout
        with self.cv:
            while not pred():
                left = end - time.time()
                if left <= 0:
                    return False
                self.cv.wait(min(left, 0.05))
        return True

    def frame(self, t=None):
        return ((t or time.time()) - self.t0) * 60 if self.t0 else None

    def wait_round_start(self):
        """Block until the first game message of a new drop; returns it."""
        self.wait(lambda: not self.game.get("dropping"), 30)
        self.wait(lambda: self.game.get("dropping") and self.game.get("frame", 99) < 6, 30)
        return self.game

    def wait_between_drops(self):
        self.wait(lambda: not self.game.get("dropping") and self.game.get("seconds_to_drop", 0) > 2, 40)

    def buy(self, side, frame="auto", tag=""):
        if frame == "auto":
            frame = int(self.frame()) if self.t0 else 0
        body = {"player": self.pid, "side": side, "frame": frame}
        st, data, t0, t1 = self.http.post("/buy", body)
        out = {"tag": tag, "body": body, "status": st, "resp": data, "t_send": t0, "t_recv": t1,
               "rtt_ms": round((t1 - t0) * 1000, 1), "frame_send": self.frame(t0)}
        log("post", path="/buy", **out)
        return out


def exp_rate(lv, waves="10,20,40,80"):
    """Rejected (free) buys between drops: concurrency and status codes."""
    for k in map(int, waves.split(",")):
        lv.wait_between_drops()
        with cf.ThreadPoolExecutor(16) as ex:
            t = time.time()
            res = list(ex.map(lambda i: lv.buy("left", 0, "rate%d" % k), range(k)))
        dt = time.time() - t
        stat = {}
        for r in res:
            key = (r["status"], json.dumps(r["resp"]))
            stat[key] = stat.get(key, 0) + 1
        rtts = sorted(r["rtt_ms"] for r in res)
        print("burst", k, "in %.2fs" % dt, "rtt ms min/med/max", rtts[0], rtts[len(rtts) // 2], rtts[-1], stat)
        time.sleep(2)
    # sustained sequential on one connection
    lv.wait_between_drops()
    lv.http = Http(1)
    t = time.time()
    n = 0
    codes = {}
    while time.time() - t < 1.5:
        r = lv.buy("right", 0, "seq")
        codes[r["status"]] = codes.get(r["status"], 0) + 1
        n += 1
    print("sequential single conn: %d requests in 1.5s, statuses %s" % (n, codes))


def exp_reset_closed(lv):
    """Reset with no shares: should work (free). Shows the response shape."""
    lv.wait_between_drops()
    st, d, t0, t1 = lv.http.post("/reset", {"player": lv.pid})
    log("post", path="/reset", status=st, resp=d, t_send=t0, t_recv=t1)
    print("reset (no shares):", st, d, "rtt %.0f ms" % ((t1 - t0) * 1000))


def exp_burst(lv, side="left", k="6", at="0"):
    """k concurrent buys on one side starting at frame `at` of a round; prints the charged-cost ladder."""
    k, at = int(k), int(at)
    lv.wait_round_start()
    lv.wait(lambda: lv.frame() >= at, 20)
    p0 = lv.me["points"]
    g = lv.game
    print("round start: frame est %.1f, msg frame %s prices %s costs %s points %s" % (lv.frame(), g.get("frame"), g["prices"], g["costs"], p0))
    with cf.ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda i: lv.buy(side, "auto", "burst"), range(k)))
    ok = [r for r in res if r["status"] == 200]
    ok.sort(key=lambda r: sum(r["resp"]["shares"].values()))
    prev = p0
    for r in ok:
        pts = r["resp"]["points"]
        print("  shares %s points %.4f cost %.4f rtt %.0f ms sent@frame %.1f recv@frame %.1f" % (
            r["resp"]["shares"], pts, prev - pts, r["rtt_ms"], r["frame_send"], lv.frame(r["t_recv"])))
        prev = pts
    for r in res:
        if r["status"] != 200:
            print("  FAIL", r["status"], r["resp"], r["body"])
    print("full resp example:", ok[0]["resp"] if ok else None)
    lv.wait(lambda: not lv.game.get("dropping"), 40)
    time.sleep(1.5)
    print("after round: me", lv.me, "last_bucket", lv.game.get("last_bucket"))


def exp_late(lv, spoof="100"):
    """After betting_open turned false (ball still falling): buy the ~certain winner side with a stale frame."""
    lv.wait_round_start()
    lv.wait(lambda: lv.game.get("dropping") and not lv.game.get("betting_open"), 30)
    g = lv.game
    side = "left" if g["prices"]["left"] >= g["prices"]["right"] else "right"
    print("closed msg: frame", g.get("frame"), "est %.1f" % lv.frame(), g["prices"], g["costs"], "-> side", side)
    for fr in (int(spoof), "auto"):
        r = lv.buy(side, fr, "late")
        print("  frame=%s ->" % fr, r["status"], r["resp"], "rtt %.0f" % r["rtt_ms"], "sent@frame %.1f" % r["frame_send"])
    lv.wait(lambda: not lv.game.get("dropping"), 20)
    time.sleep(1)
    print("after round: me", lv.me, "last_bucket", lv.game.get("last_bucket"))


def exp_frame(lv):
    """What does the `frame` field of /buy do? Stale, absurd and non-numeric values while betting is open."""
    lv.wait_round_start()
    lv.wait(lambda: lv.frame() >= 40, 20)
    g = lv.game
    side = "left" if g["costs"]["left"] <= g["costs"]["right"] else "right"
    print("quote msg frame", g.get("frame"), g["prices"], g["costs"], "est frame %.1f" % lv.frame(), "points", lv.me["points"])
    for fr in ("x", -5, 999999, 5):
        r = lv.buy(side, fr, "frame")
        resp = r["resp"]
        print("  frame=%r ->" % (fr,), r["status"], resp if r["status"] != 200 else {"points": resp["points"], "shares": resp["shares"]},
              "sent@frame %.1f" % r["frame_send"])
    lv.wait(lambda: not lv.game.get("dropping"), 40)
    time.sleep(1)
    print("after round: me", lv.me, "last_bucket", lv.game.get("last_bucket"))


def exp_reset_holding(lv):
    """Buy one share, then /reset while holding it (round running), and again right after settlement."""
    lv.wait_round_start()
    lv.wait(lambda: lv.frame() >= 30, 20)
    g = lv.game
    side = "left" if g["costs"]["left"] <= g["costs"]["right"] else "right"
    r = lv.buy(side, "auto", "reset_holding")
    print("buy", side, r["status"], r["resp"].get("shares") if r["status"] == 200 else r["resp"])
    for i in range(2):
        st, d, t0, t1 = lv.http.post("/reset", {"player": lv.pid})
        log("post", path="/reset", status=st, resp=d, t_send=t0, t_recv=t1, tag="holding")
        print("reset while holding:", st, d, "frame %.1f" % lv.frame(t0))
    lv.wait(lambda: not lv.game.get("dropping"), 40)
    t_land = lv.t_game
    lv.wait(lambda: lv.me and lv.me.get("last_won") is not None and not lv.game.get("dropping"), 5)
    st, d, t0, t1 = lv.http.post("/reset", {"player": lv.pid})
    log("post", path="/reset", status=st, resp=d, t_send=t0, t_recv=t1, tag="after")
    print("reset after landing:", st, d, "(me before reset: %s)" % lv.me)


def fit_b(raw_glob="data/raw/*.jsonl"):
    """Offline: LMSR liquidity b from every recorded (price, cost) pair (read-only on the recorder's files).

    LMSR: price_s = e^{q_s/b} / sum e^{q/b}; cost of one more share on s = C(q+e_s) - C(q) = b ln(1 + price_s (e^{1/b} - 1)),
    charged rounded to cents. Net shares d = q_left - q_right are integers, so price = sigmoid(d/b) rounded to cents.
    """
    import glob
    import math
    rows = set()
    for f in sorted(glob.glob(raw_glob)):
        for line in open(f):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("event") == "game" and "costs" in d["data"]:
                g = d["data"]
                rows.add((g["prices"]["left"], g["prices"]["right"], g["costs"]["left"], g["costs"]["right"]))
    sig = lambda x: 1 / (1 + math.exp(-x))
    print("distinct (price,cost) rows:", len(rows))
    for b in (5, 6, 6.5, 6.8, 7, 7.2, 7.5, 8, 9):
        okp = okc = 0
        for pl, pr, cl, cr in rows:
            q = min(range(-80, 81), key=lambda d: abs(sig(d / b) - pl))
            okp += abs(sig(q / b) - pl) < 0.0051
            cL = b * (math.log(math.exp((q + 1) / b) + 1) - math.log(math.exp(q / b) + 1))
            cR = b * (math.log(math.exp(q / b) + math.exp(1 / b)) - math.log(math.exp(q / b) + 1))
            okc += (round(cL, 2) == cl) + (round(cR, 2) == cr)
        print("b=%-4s price-lattice match %.3f   cost match %.3f" % (b, okp / len(rows), okc / (2 * len(rows))))


EXPERIMENTS = {k[4:]: v for k, v in globals().items() if k.startswith("exp_")}

if __name__ == "__main__":
    name, args = sys.argv[1], sys.argv[2:]
    if name == "fit":
        fit_b(*args)
    else:
        EXPERIMENTS[name](Live(), *args)
