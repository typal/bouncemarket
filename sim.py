"""Bouncemarket ball physics model (the thing being optimized).

Contract used by bench.py and the live bot:
  sim = Sim(board)                      # board = /board JSON
  sim.run(state, n) -> list[(x, y)]     # positions for the next n frames after `state`
  sim.landing(state) -> "left"|"right"  # bucket the ball ends in
state = (x, y, vx, vy) in px and px/frame; frame 0 of a drop is (x0, 0, 0, 0).
Positions are per 1/60 s frame, as the server streams them.
"""
import math

GRAVITY = 0.11       # px / frame^2
RESTITUTION = 0.5    # normal velocity kept after a bounce
MAX_FRAMES = 2000


class Sim:
    def __init__(self, board):
        self.w = board["width"]
        self.h = board["height"]
        self.r = board["ball_r"]
        self.pin_r = board["pin_r"]
        self.top = board["last_row_y"]
        self.slant = board["wall_slant"]
        self.mid = self.w / 2
        self.pins = [tuple(p) for p in board["pins"]]
        # Wall normals: left wall runs (0,0)->(slant,h), right wall (w,0)->(w-slant,h).
        n = math.hypot(self.h, self.slant)
        self.left_n = (self.h / n, -self.slant / n)
        self.right_n = (-self.h / n, -self.slant / n)

    def _bounce(self, x, y, vx, vy, nx, ny, depth):
        # Push out along the normal, reflect the normal velocity component.
        x += nx * depth
        y += ny * depth
        vn = vx * nx + vy * ny
        if vn < 0:
            vx -= (1 + RESTITUTION) * vn * nx
            vy -= (1 + RESTITUTION) * vn * ny
        return x, y, vx, vy

    def step(self, x, y, vx, vy):
        vy += GRAVITY
        x += vx
        y += vy
        r = self.r
        # Pins.
        reach = r + self.pin_r
        for px, py in self.pins:
            dx = x - px
            dy = y - py
            if abs(dx) < reach and abs(dy) < reach:
                d = math.hypot(dx, dy)
                if 0 < d < reach:
                    x, y, vx, vy = self._bounce(x, y, vx, vy, dx / d, dy / d, reach - d)
        # Slanted walls: signed distance from each wall line.
        lx = x - self.slant * y / self.h
        nx, ny = self.left_n
        dist = lx * nx
        if dist < r:
            x, y, vx, vy = self._bounce(x, y, vx, vy, nx, ny, r - dist)
        rx = (self.w - self.slant * y / self.h) - x
        nx, ny = self.right_n
        dist = rx * -nx
        if dist < r:
            x, y, vx, vy = self._bounce(x, y, vx, vy, nx, ny, r - dist)
        # Divider: vertical segment x=mid from y=top to floor, treated as a thin line.
        if y > self.top - r:
            if y >= self.top:
                dx = x - self.mid
                if abs(dx) < r:
                    s = 1 if dx >= 0 else -1
                    x, y, vx, vy = self._bounce(x, y, vx, vy, s, 0.0, r - abs(dx))
            else:
                dx = x - self.mid
                dy = y - self.top
                d = math.hypot(dx, dy)
                if 0 < d < r:
                    x, y, vx, vy = self._bounce(x, y, vx, vy, dx / d, dy / d, r - d)
        # Floor.
        if y > self.h - r:
            x, y, vx, vy = self._bounce(x, y, vx, vy, 0.0, -1.0, y - (self.h - r))
        return x, y, vx, vy

    def run(self, state, n):
        x, y, vx, vy = state
        out = []
        for _ in range(n):
            x, y, vx, vy = self.step(x, y, vx, vy)
            out.append((x, y))
        return out

    def landing(self, state):
        x, y, vx, vy = state
        for _ in range(MAX_FRAMES):
            x, y, vx, vy = self.step(x, y, vx, vy)
            if y > self.top + self.r:
                break
        return "left" if x < self.mid else "right"

    def state_from(self, prev, cur):
        """State at `cur` from two consecutive recorded positions (0.1 px rounding)."""
        return (cur[0], cur[1], cur[0] - prev[0], cur[1] - prev[1])
