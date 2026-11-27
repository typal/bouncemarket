"""Backtester for bouncemarket strategies: replays data/rounds.jsonl message by message.

    python3 backtest.py --strategy follow|lookahead [--b B] [--latency K] [--latency-ms MS]
                        [--param key=value ...] [--tune] [--characterize]
                        [--rounds-file PATH] [--max-rounds N] [--split 0.6] [--bankroll 10]

Prints rounds used, PnL per round, hit rate, avg cost per share for a time-ordered train/test
split (first `split` fraction of rounds = train, rest = test; --tune picks parameters on train).

Replay model
  - Each round's `msgs` are replayed in recorded order. At each message the strategy sees only
    what was observable: frame, prices, costs, betting_open, and the positions revealed so far
    (list index == frame; they run ~13 frames AHEAD of `frame`), plus its own filled shares,
    cash, in-flight orders and the price/cost history of earlier messages.
  - Orders decided at message j execute at message j+K (--latency K; K=0: at the very message
    that triggered them) and at least --latency-ms after message j's recv time. They fill only if
    betting_open is True at the executing message, else they are dropped.
  - --latency-frames F: instead execute F frames after the deciding message's frame, at prices
    interpolated (logit-linear) between the two messages around that frame; betting is open iff
    that frame < close_frame. Measured buy RTT is ~12 frames (195 ms).
  - Fill price: recorded cost of that side (the AMM's charge for one share incl. its markup),
    shifted for our own earlier fills in the round, plus LMSR price impact for n > 1:
        p_eff   = sigmoid(logit(p_recorded_left) + (our_left - our_right) / b)
        1st     = cost_recorded[s] + (p_eff[s] - p_recorded[s])
        total   = n * 1st + [L(n) - n * L(1)],   L(n) = b * ln(1 + p_eff[s] * (e^(n/b) - 1))
    b (--b, shares) is the assumed LMSR liquidity; the AMM slice measures the real one. n=1 at
    zero own position costs exactly the recorded cost. Our flow never changes later recorded
    prices (other players are not reactive in the replay).
  - Every round starts with --bankroll points (default 10, the guest start); orders are cut to
    what the cash affords. PnL = winning shares * 1 - spent.

Strategy interface (strategies/<name>.py exports class Strategy, registered in STRATEGIES below)
    class Strategy:
        GRID = {"param": [values, ...]}  # or list of such dicts; optional; swept by --tune on train
        def __init__(self, **params): ...        # params from --param key=value (numbers parsed)
        def fit(self, train_rounds, board): ...  # optional; may use train rounds only
        def begin_round(self, board): ...        # called before each round
        def on_message(self, obs) -> list[(side, n)]   # side "left"|"right", n >= 1 shares
    obs (Obs): .i msg index, .t recv time, .frame, .betting_open, .prices{left,right},
        .costs{left,right}, .positions list[[x, y]] revealed so far (len = first_position+n),
        .history list of earlier (frame, p_left, cost_left, cost_right), .cash, .shares{left,right},
        .pending{left,right} (ordered, not yet executed), .board.
    A physics or x0 predictor plugs in as a function predict(obs) -> p_left in [0, 1] (or None
    if no call) registered in strategies.lookahead.PREDICTORS; the lookahead strategy calibrates
    it on the train rounds (accuracy per y bucket) and buys when calibrated prob - cost > margin.
"""
import argparse
import importlib
import itertools
import json
import math
import statistics as st
import sys

STRATEGIES = {"follow": "strategies.follow", "lookahead": "strategies.lookahead"}
SIDES = ("left", "right")


class Obs:
    __slots__ = ("i", "t", "frame", "betting_open", "prices", "costs", "positions", "history",
                 "cash", "shares", "pending", "board")


def load_rounds(path, max_rounds=None):
    rounds = []
    for line in open(path):
        r = json.loads(line)
        r["positions"] = [r["positions"][str(f)] for f in range(len(r["positions"]))]
        rounds.append(r)
        if max_rounds and len(rounds) >= max_rounds:
            break
    return rounds


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _lmsr(p_s, n, b):
    return b * math.log1p(p_s * math.expm1(n / b))


def fill_cost(side, n, prices, costs, own_net, b):
    """Total points charged for n shares of `side` under the replay's own-impact model."""
    pl = 1 / (1 + math.exp(-(_logit(prices["left"]) + own_net / b)))
    p_eff = {"left": pl, "right": 1 - pl}
    first = costs[side] + (p_eff[side] - prices[side])
    return n * first + (_lmsr(p_eff[side], n, b) - n * _lmsr(p_eff[side], 1, b))


def max_affordable(side, n, prices, costs, own_net, b, cash):
    while n >= 1 and fill_cost(side, n, prices, costs, own_net, b) > cash + 1e-9:
        n -= 1
    return n


def interp_quote(msgs, k, target):
    """Prices/costs at frame `target` between msgs[k-1] and msgs[k] (logit-linear in price)."""
    a, c = msgs[k - 1], msgs[k]
    span = c["frame"] - a["frame"]
    w = 1.0 if span <= 0 else min(max((target - a["frame"]) / span, 0.0), 1.0)
    la, lc = _logit(a["prices"]["left"]), _logit(c["prices"]["left"])
    pl = 1 / (1 + math.exp(-(la + w * (lc - la))))
    prices = {"left": pl, "right": 1 - pl}
    costs = {s: a["costs"][s] + (prices[s] - a["prices"][s]) for s in SIDES}
    return prices, costs


def replay_round(strategy, rnd, board, b=20.0, latency=0, latency_ms=0.0, bankroll=10.0, latency_frames=0.0):
    msgs = rnd["msgs"]
    pos = rnd["positions"]
    strategy.begin_round(board)
    cash = bankroll
    shares = {"left": 0, "right": 0}
    pending = []  # [exec_idx, side, n]
    history = []
    fills = []  # (side, n, total_cost)
    for j, m in enumerate(msgs):
        # Execute due orders first (they were decided on earlier messages).
        due = [p for p in pending if p[0] <= j]
        pending = [p for p in pending if p[0] > j]
        for _, side, n, target in due:
            if target is None:
                prices, costs, is_open = m["prices"], m["costs"], m["betting_open"]
            else:
                prices, costs = interp_quote(msgs, j, target)
                is_open = rnd["close_frame"] is None or target < rnd["close_frame"]
            if not is_open:
                continue
            net = shares["left"] - shares["right"]
            n = max_affordable(side, n, prices, costs, net, b, cash)
            if n < 1:
                continue
            c = fill_cost(side, n, prices, costs, net, b)
            cash -= c
            shares[side] += n
            fills.append((side, n, c))
        obs = Obs()
        obs.i, obs.t, obs.frame, obs.betting_open = j, m["t"], m["frame"], m["betting_open"]
        obs.prices, obs.costs, obs.board = m["prices"], m["costs"], board
        obs.positions = pos[: m["first_position"] + m["n"]]
        obs.history = list(history)
        obs.cash, obs.shares = cash, dict(shares)
        pend = {"left": 0, "right": 0}
        for _, side, n, _t in pending:
            pend[side] += n
        obs.pending = pend
        history.append((m["frame"], m["prices"]["left"], m["costs"]["left"], m["costs"]["right"]))
        if m["betting_open"]:
            for side, n in strategy.on_message(obs) or []:
                if side not in SIDES or n < 1:
                    continue
                k = j + latency
                target = None
                if latency_frames:
                    target = m["frame"] + latency_frames
                    k = j + 1
                    while k < len(msgs) and msgs[k]["frame"] < target:
                        k += 1
                while k < len(msgs) and msgs[k]["t"] < m["t"] + latency_ms / 1000.0:
                    k += 1
                if k < len(msgs):
                    if k == j and target is None:  # zero latency: fill right now at this message's cost
                        net = shares["left"] - shares["right"]
                        n = max_affordable(side, int(n), m["prices"], m["costs"], net, b, cash)
                        if n >= 1:
                            c = fill_cost(side, n, m["prices"], m["costs"], net, b)
                            cash -= c
                            shares[side] += n
                            fills.append((side, n, c))
                    else:
                        pending.append([k, side, int(n), target])
    won = shares[rnd["outcome"]]
    spent = bankroll - cash
    return {"pnl": won - spent, "spent": spent, "shares": shares["left"] + shares["right"], "won": won,
            "fills": fills}


def summarize(results):
    n = len(results)
    if not n:
        return {"rounds": 0}
    pnls = [r["pnl"] for r in results]
    shares = sum(r["shares"] for r in results)
    traded = [r for r in results if r["shares"]]
    return {
        "rounds": n,
        "traded": len(traded),
        "pnl_per_round": st.mean(pnls),
        "pnl_se": st.stdev(pnls) / math.sqrt(n) if n > 1 else float("nan"),
        "pnl_total": sum(pnls),
        "shares": shares,
        "hit_rate": sum(r["won"] for r in results) / shares if shares else float("nan"),
        "round_win_rate": sum(r["pnl"] > 0 for r in traded) / len(traded) if traded else float("nan"),
        "avg_cost": sum(r["spent"] for r in results) / shares if shares else float("nan"),
    }


def evaluate(cls, params, rounds, board, args, fit_rounds=None):
    strat = cls(**params)
    if hasattr(strat, "fit"):
        strat.fit(fit_rounds if fit_rounds is not None else [], board)
    return summarize([replay_round(strat, r, board, args.b, args.latency, args.latency_ms, args.bankroll,
                                  args.latency_frames) for r in rounds])


def fmt(label, s):
    if not s["rounds"]:
        return f"{label}: no rounds"
    return (f"{label}: rounds={s['rounds']} traded={s['traded']} pnl/round={s['pnl_per_round']:+.4f}"
            f" (se {s['pnl_se']:.4f}) total={s['pnl_total']:+.2f} shares={s['shares']}"
            f" hit_rate={s['hit_rate']:.3f} round_win={s['round_win_rate']:.3f} avg_cost={s['avg_cost']:.3f}")


def parse_params(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def characterize(rounds):
    print(f"rounds={len(rounds)}  outcome left={sum(r['outcome'] == 'left' for r in rounds)}"
          f" right={sum(r['outcome'] == 'right' for r in rounds)}")

    def dist(name, xs):
        xs = sorted(xs)
        q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
        print(f"{name}: min={xs[0]} p25={q(.25)} median={q(.5)} p75={q(.75)} max={xs[-1]} mean={st.mean(xs):.0f}")

    dist("drop length (frames)", [len(r["positions"]) for r in rounds])
    dist("close_frame", [r["close_frame"] for r in rounds if r["close_frame"]])
    dist("frames between close and last position",
         [len(r["positions"]) - r["close_frame"] for r in rounds if r["close_frame"]])
    dist("msgs per round", [len(r["msgs"]) for r in rounds])
    gaps = [b["frame"] - a["frame"] for r in rounds for a, b in zip(r["msgs"], r["msgs"][1:]) if b["frame"] > a["frame"]]
    print(f"msg frame gap: 36 in {sum(g > 20 for g in gaps) / len(gaps):.0%} of gaps (early), ~6 otherwise")
    # Informed money: first frame the eventual winner's price is >= 0.9 and stays there.
    for thr in (0.7, 0.9):
        fr = []
        for r in rounds:
            w = r["outcome"]
            ms = r["msgs"]
            for k, m in enumerate(ms):
                if all(x["prices"][w] >= thr for x in ms[k:] if x["betting_open"]):
                    fr.append(m["frame"])
                    break
        dist(f"frame winner price >= {thr} for good", fr)
    # Price move vs frame, accuracy of side-of-price by frame bucket.
    print("frame bucket | n msgs | price-side wins | mean |p-.5| | mean cost of price-side")
    bucket = {}
    for r in rounds:
        for m in r["msgs"]:
            if not m["betting_open"]:
                continue
            pl = m["prices"]["left"]
            if abs(pl - 0.5) < 0.005:
                continue
            side = "left" if pl > 0.5 else "right"
            bucket.setdefault(m["frame"] // 60, []).append((side == r["outcome"], abs(pl - .5), m["costs"][side]))
    for k in sorted(bucket):
        v = bucket[k]
        if len(v) >= 5:
            print(f"  {k * 60:4d}-{k * 60 + 59:<4d} {len(v):5d}   {st.mean(x[0] for x in v):.2f}   "
                  f"{st.mean(x[1] for x in v):.2f}   {st.mean(x[2] for x in v):.3f}")
    # Calibration of the left price.
    print("calibration (betting-open msgs): price_left bin | n | left won | mean bin price")
    cal = {}
    for r in rounds:
        for m in r["msgs"]:
            if m["betting_open"]:
                p = m["prices"]["left"]
                cal.setdefault(min(int(p * 10), 9), []).append((p, r["outcome"] == "left"))
    for k in sorted(cal):
        v = cal[k]
        print(f"  {k / 10:.1f}-{k / 10 + .1:.1f}  {len(v):5d}  {st.mean(x[1] for x in v):.2f}  {st.mean(x[0] for x in v):.2f}")
    # Per side price bin, early vs late: win rate vs what buying costs (edge of buying that side).
    print("edge of buying a side by its price bin (betting-open msgs): bin | n | win | cost | edge, early (frame<250) / late")
    for name, sel in (("early", lambda f: f < 250), ("late", lambda f: f >= 250)):
        tab = {}
        for r in rounds:
            for m in r["msgs"]:
                if m["betting_open"] and sel(m["frame"]):
                    for s in SIDES:
                        tab.setdefault(min(int(m["prices"][s] * 10), 9), []).append((s == r["outcome"], m["costs"][s]))
        for k in sorted(tab):
            v = tab[k]
            w, c = st.mean(x[0] for x in v), st.mean(x[1] for x in v)
            print(f"  {name:5s} {k / 10:.1f}-{k / 10 + .1:.1f} {len(v):5d}  win {w:.2f}  cost {c:.2f}  edge {w - c:+.2f}")
    # Price at the last betting-open message vs outcome.
    last = []
    for r in rounds:
        ms = [m for m in r["msgs"] if m["betting_open"]]
        if ms:
            pl = ms[-1]["prices"]["left"]
            last.append((pl, r["outcome"] == "left"))
    wrong = sum((p > .5) != w for p, w in last if p != .5)
    brier = st.mean((p - w) ** 2 for p, w in last)
    print(f"price at last open msg: wrong side {wrong}/{len(last)}, Brier {brier:.4f}")
    # Early-move side (price toward one side at frame >= F with |p-.5| >= T) wins how often.
    print("early move: first msg with |p_left-.5| >= T at frame <= F -> side wins (n)")
    for F in (60, 120, 200, 300):
        row = []
        for T in (0.1, 0.2, 0.3, 0.4):
            hits = []
            for r in rounds:
                for m in r["msgs"]:
                    if m["frame"] > F:
                        break
                    pl = m["prices"]["left"]
                    if m["betting_open"] and abs(pl - .5) >= T:
                        hits.append(("left" if pl > .5 else "right") == r["outcome"])
                        break
            row.append(f"T{T}: {st.mean(hits):.2f} ({len(hits)})" if hits else f"T{T}: -")
        print(f"  F<={F}: " + "  ".join(row))
    # Price persistence: how stale is a price one message later (decides latency sensitivity).
    pairs = [(a["prices"]["left"], b["prices"]["left"], b["frame"] - a["frame"], a["frame"])
             for r in rounds for a, b in zip(r["msgs"], r["msgs"][1:])
             if a["betting_open"] and b["betting_open"] and a["frame"] < 250 and b["frame"] > a["frame"]]
    if pairs:
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        mx, my = st.mean(xs), st.mean(ys)
        corr = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(
            sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        unchanged = sum(abs(x - y) < 0.005 for x, y in zip(xs, ys)) / len(xs)
        print(f"early price persistence (frame<250, consecutive msgs, n={len(pairs)}): corr(p_t, p_t+1)={corr:.2f}"
              f" mean|dp|={st.mean(abs(x - y) for x, y in zip(xs, ys)):.2f} unchanged={unchanged:.0%}"
              f" mean frame gap={st.mean(p[2] for p in pairs):.0f}")
    # Markup of cost over price (to calibrate b).
    xs, ys = [], []
    for r in rounds:
        for m in r["msgs"]:
            for s in SIDES:
                p = m["prices"][s]
                if 0.05 < p < 0.95:
                    xs.append(p * (1 - p))
                    ys.append(m["costs"][s] - p)
    slope = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    print(f"markup: cost-price ~ {slope:.3f} * p(1-p)  => b ~ {1 / (2 * slope):.1f} (avg-cost LMSR) "
          f"or {1 / slope:.1f} (post-trade price); n={len(xs)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strategy", choices=sorted(STRATEGIES))
    ap.add_argument("--b", type=float, default=20.0, help="assumed LMSR liquidity (shares)")
    ap.add_argument("--latency", type=int, default=0, help="orders execute K messages later")
    ap.add_argument("--latency-ms", type=float, default=0.0, help="and at least this many ms later")
    ap.add_argument("--latency-frames", type=float, default=0.0,
                    help="execute F frames after the deciding msg at logit-interpolated prices (RTT ~12)")
    ap.add_argument("--bankroll", type=float, default=10.0)
    ap.add_argument("--rounds-file", default="data/rounds.jsonl")
    ap.add_argument("--max-rounds", type=int, default=None, help="use only the first N rounds")
    ap.add_argument("--split", type=float, default=0.6, help="train fraction (time-ordered)")
    ap.add_argument("--param", action="append", help="strategy param key=value")
    ap.add_argument("--tune", action="store_true", help="grid-search strategy GRID on train rounds")
    ap.add_argument("--top", type=int, default=5, help="rows printed by --tune")
    ap.add_argument("--characterize", action="store_true")
    args = ap.parse_args()

    board = json.load(open("data/board.json"))
    rounds = load_rounds(args.rounds_file, args.max_rounds)
    cut = int(len(rounds) * args.split)
    train, test = rounds[:cut], rounds[cut:]
    print(f"rounds used: {len(rounds)} (train {len(train)}, test {len(test)}) from {args.rounds_file}")
    if args.characterize:
        characterize(rounds)
    if not args.strategy:
        return
    cls = importlib.import_module(STRATEGIES[args.strategy]).Strategy
    params = parse_params(args.param)
    print(f"strategy={args.strategy} b={args.b} latency={args.latency} latency_ms={args.latency_ms} latency_frames={args.latency_frames}"
          f" bankroll={args.bankroll}")
    if args.tune:
        grids = getattr(cls, "GRID", [{}])
        grids = [grids] if isinstance(grids, dict) else grids
        scored = []
        for g in grids:
            if any(k in g and v not in g[k] for k, v in params.items()):
                continue  # grid incompatible with a fixed --param
            grid = dict(g)
            grid.update({k: [v] for k, v in params.items()})
            keys = sorted(grid)
            for combo in itertools.product(*(grid[k] for k in keys)):
                p = dict(zip(keys, combo))
                s = evaluate(cls, p, train, board, args, fit_rounds=train)
                scored.append((s["pnl_per_round"] if s["rounds"] else -9, p, s))
        scored.sort(key=lambda x: -x[0])
        print(f"tuned {len(scored)} combos on train; top {args.top}:")
        for _, p, s in scored[: args.top]:
            print("  " + fmt(json.dumps(p), s))
        params = scored[0][1]
        print(f"chosen: {params}")
    print(fmt("train", evaluate(cls, params, train, board, args, fit_rounds=train)))
    print(fmt("test ", evaluate(cls, params, test, board, args, fit_rounds=train)))
    print(fmt("all  ", evaluate(cls, params, rounds, board, args, fit_rounds=train)))


if __name__ == "__main__":
    sys.path.insert(0, ".")
    main()
