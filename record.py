"""Record the public bouncemarket SSE stream, for fixtures and strategy backtests.

data/raw/YYYY-MM-DD.jsonl (UTC day): every public event as received, one line each:
  {"t": recv_unix_time, "event": "game"|"leaderboard"|"card"|..., "data": {...}}
  plus {"t": ..., "event": "_reconnect", "data": {"error": ...}} when the stream drops,
  so a backtest can tell gaps from quiet periods. Private "me" events are skipped.

data/rounds.jsonl: one JSON line per completed round, derived from the same stream:
  {"positions": {frame: [x, y]}, "outcome": "left"|"right", "close_frame": int|None,
   "msgs": [{"t": recv_time, "frame": int, "first_position": int, "n": len(positions),
             "betting_open": bool, "prices": {...}, "costs": {...}}]}
Live network; the benchmark reads only frozen copies (data/fixtures.jsonl).
"""
import datetime
import json
import os
import sys
import time
import urllib.request
import uuid

URL = "https://bouncemarket.minhanhday.com/events?player="
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/rounds.jsonl"
RAW_DIR = "data/raw"


def raw_write(t, event, data):
    day = datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%d")
    with open(os.path.join(RAW_DIR, day + ".jsonl"), "a") as f:
        f.write(json.dumps({"t": t, "event": event, "data": data}, separators=(",", ":")) + "\n")


def stream(player):
    req = urllib.request.Request(URL + player, headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        event = None
        for raw in resp:
            line = raw.decode().rstrip("\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event != "me":
                t = time.time()
                data = json.loads(line[5:])
                raw_write(t, event, data)
                if event == "game":
                    yield t, data


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    # A fixed player id per machine, so reconnects and restarts don't mint new guest players.
    id_file = "data/recorder_player_id"
    if not os.path.exists(id_file):
        with open(id_file, "w") as f:
            f.write(str(uuid.uuid4()))
    player = open(id_file).read().strip()
    cur = None
    n = 0
    while True:
        try:
            for t, g in stream(player):
                if g["dropping"]:
                    if cur is None:
                        if g["first_position"] != 0:
                            continue  # joined mid-drop; wait for a full round
                        cur = {"positions": {}, "close_frame": None, "msgs": []}
                    for i, p in enumerate(g["positions"]):
                        cur["positions"][g["first_position"] + i] = p
                    if not g["betting_open"] and cur["close_frame"] is None:
                        cur["close_frame"] = g["frame"]
                    cur["msgs"].append({
                        "t": t, "frame": g["frame"], "first_position": g["first_position"],
                        "n": len(g["positions"]), "betting_open": g["betting_open"],
                        "prices": g["prices"], "costs": g.get("costs"),
                    })
                elif cur is not None:
                    cur["outcome"] = g["last_bucket"]
                    with open(OUT, "a") as f:
                        f.write(json.dumps(cur) + "\n")
                    n += 1
                    print(f"round {n}: {cur['outcome']} frames={len(cur['positions'])}", flush=True)
                    cur = None
        except Exception as e:  # reconnect on stream end / network error
            print("reconnect:", e, flush=True)
            raw_write(time.time(), "_reconnect", {"error": str(e)})
            cur = None
            time.sleep(2)


if __name__ == "__main__":
    main()
