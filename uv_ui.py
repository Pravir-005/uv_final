#!/usr/bin/env python3
"""UV visual - a Mobius band on a black background.
Blue = normal   Red = focus mode   Vibrates while UV speaks.

Run:   ~/uv/.venv/bin/python ~/uv/uv_ui.py        (add --frameless for no title bar)
Keys:  F = toggle focus (test)   SPACE = toggle speaking (test)   ESC / Q = quit
uv.py talks to this window over UDP on 127.0.0.1:47474.
"""
import math, socket, sys, time
import numpy as np
import pygame

PORT = 47474
BLUE = np.array([45.0, 140.0, 255.0])
RED = np.array([255.0, 50.0, 60.0])
HALF_W = 0.42        # half width of the band
CAM = 4.2            # camera distance

# ---------- geometry: a Mobius band drawn as lines ----------
def surf(u, v):
    r = 1 + v * HALF_W * np.cos(u / 2)
    return np.stack([r * np.cos(u), r * np.sin(u), v * HALF_W * np.sin(u / 2)], axis=1)

us, vs, sa, sb, sw = [], [], [], [], []
n_pts = 0
def add(u, v, weight):
    global n_pts
    us.append(u); vs.append(v)
    idx = np.arange(n_pts, n_pts + len(u) - 1)
    sa.append(idx); sb.append(idx + 1); sw.append(np.full(len(idx), weight))
    n_pts += len(u)

for v, turns in [(0.0, 1), (0.35, 2), (0.7, 2), (1.0, 2)]:      # lines running along the band
    n = 110 * turns + 1
    add(np.linspace(0, 2 * math.pi * turns, n), np.full(n, v), 1.0)
for k in range(44):                                             # cross rungs
    add(np.full(5, 2 * math.pi * k / 44), np.linspace(-1, 1, 5), 0.45)

U, V = np.concatenate(us), np.concatenate(vs)
SA, SB, SW = np.concatenate(sa), np.concatenate(sb), np.concatenate(sw)
BASE = surf(U, V)

def rotation(angle, tilt):
    ca, sa_, ct, st = math.cos(angle), math.sin(angle), math.cos(tilt), math.sin(tilt)
    ry = np.array([[ca, 0, sa_], [0, 1, 0], [-sa_, 0, ca]])
    rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    return rx @ ry

def deform(p, amp, t):
    """Vibration: a ripple travelling along the band plus a fine shake."""
    if amp < 0.01:
        return p
    wave = np.sin(10 * U + 38 * t)[:, None]
    p = p * (1 + 0.07 * amp * wave)
    return p + np.random.normal(0, 0.015 * amp, p.shape)

# ---------- main ----------
def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", PORT))
    except OSError:
        print("The UV visual is already running.")
        return
    sock.setblocking(False)

    pygame.init()
    flags = pygame.RESIZABLE | (pygame.NOFRAME if "--frameless" in sys.argv else 0)
    screen = pygame.display.set_mode((440, 440), flags)
    pygame.display.set_caption("UV")
    clock = pygame.time.Clock()
    layer = pygame.Surface(screen.get_size())

    state, focus = "idle", False
    level, last_level = 0.0, 0.0
    amp, angle, speed, bright = 0.0, 0.0, 0.3, 1.0
    color = BLUE.copy()
    t0 = time.time()

    while True:
        dt = clock.tick(50) / 1000
        t = time.time() - t0

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.VIDEORESIZE:
                layer = pygame.Surface(screen.get_size())
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    return
                if e.key == pygame.K_f:
                    focus = not focus
                if e.key == pygame.K_SPACE:
                    state = "idle" if state == "speaking" else "speaking"

        while True:                                   # messages from uv.py
            try:
                data, _ = sock.recvfrom(256)
            except OSError:
                break
            msg = data.decode(errors="ignore").strip()
            if msg.startswith("state:"):
                state = msg[6:]
            elif msg.startswith("focus:"):
                focus = msg[6:] == "1"
            elif msg.startswith("level:"):
                try:
                    level, last_level = float(msg[6:]), t
                except ValueError:
                    pass
            elif msg == "quit":
                return

        # smooth the animation values
        color += ((RED if focus else BLUE) - color) * min(1, dt * 5)
        speed_t = {"sleep": 0.12, "idle": 0.3, "listening": 0.45, "thinking": 1.1, "speaking": 0.4}.get(state, 0.3)
        speed += (speed_t - speed) * min(1, dt * 3)
        angle += speed * dt
        bright += ((0.35 if state == "sleep" else 1.0) - bright) * min(1, dt * 3)
        if state == "speaking":
            amp_t = level if t - last_level < 0.4 else 0.5 + 0.25 * math.sin(t * 9)
        else:
            amp_t = 0.0
        amp += (amp_t - amp) * min(1, dt * 16)

        # render
        w, h = screen.get_size()
        layer.fill((0, 0, 0))
        p = deform(BASE, amp, t) @ rotation(angle, 1.0 + 0.12 * math.sin(t * 0.4)).T
        f = CAM / (CAM + p[:, 2])
        scale = min(w, h) * 0.30 * (1 + 0.02 * math.sin(t * 2.2))
        xy = np.column_stack((w / 2 + p[:, 0] * f * scale, h / 2 - p[:, 1] * f * scale))
        depth = np.clip(0.6 - 0.35 * p[:, 2], 0.2, 1.0)
        shade = ((depth[SA] + depth[SB]) / 2) * SW * bright
        cols = np.clip(color[None, :] * shade[:, None], 0, 255).astype(int).tolist()
        for a, b, c in zip(xy[SA].tolist(), xy[SB].tolist(), cols):
            pygame.draw.line(layer, c, a, b, 2)

        screen.fill((0, 0, 0))
        screen.blit(layer, (0, 0))
        small = pygame.transform.smoothscale(layer, (max(1, w // 8), max(1, h // 8)))
        screen.blit(pygame.transform.smoothscale(small, (w, h)), (0, 0), special_flags=pygame.BLEND_RGB_ADD)  # glow
        pygame.display.flip()

if __name__ == "__main__":
    main()