"""Live bouncemarket trader (client layer; trading logic is added below)."""
import http.client
import json
import queue
import threading
import time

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
