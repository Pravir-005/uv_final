#!/usr/bin/env python3
"""UV visual - a living Mobius band with a glowing grid, on a black background.

Blue = normal    Red = focus mode    Heartbeat always on    Vibrates while UV speaks
Move the mouse over the band: watery ripples bend the grid.  Click: splash.

Run:   ~/uv/.venv/bin/python ~/uv/uv_ui.py        (options: --frameless  --low  --nogrid)
Keys:  F = toggle focus (test)   SPACE = toggle speaking (test)   G = toggle grid   ESC / Q = quit
uv.py talks to this window over UDP on 127.0.0.1:47474.
"""
import math, socket, sys, time
import numpy as np
import pygame

PORT = 47474
F32 = np.float32
LOW = "--low" in sys.argv                                   # use on a slower machine
NU, NV = (340, 46) if LOW else (520, 70)                    # surface grid = also the water grid
GRID_LAT, GRID_RUNGS = (7, 44) if LOW else (9, 64)          # grid: lines along the band / rungs across it
GRID_U, GRID_V = (170, 13) if LOW else (260, 17)            # samples per grid line
W_HALF, CAM = 0.42, 4.2
SURF_GAIN = 0.40 * (520 * 70) / (NU * NV)                   # brightness of the glowing surface
GRID_GAIN = 1.3                                             # brightness of the grid lines
SUBSTEPS, C2, DAMP = 4, 0.40, 0.996                         # water: steps per frame, wave speed, damping
DISP = 0.11                                                 # how far ripples lift the surface

BLUE, BLUE_HL = np.array([30, 110, 255], F32), np.array([170, 225, 255], F32)
RED, RED_HL = np.array([255, 45, 60], F32), np.array([255, 205, 165], F32)
LIGHT = np.array([-0.45, 0.55, -0.70], F32)
LIGHT /= np.linalg.norm(LIGHT)
HALF = LIGHT + np.array([0, 0, -1], F32)
HALF /= np.linalg.norm(HALF)

rng = np.random.default_rng(7)

# ---------------- geometry ----------------
class Pts:
    """A set of points on the Mobius band with analytic normals and a link to the water grid."""
    def __init__(self, u, v, lookup=True):
        self.u, self.v = u.astype(F32), v.astype(F32)
        cu, su = np.cos(self.u), np.sin(self.u)
        ch, sh = np.cos(self.u / 2), np.sin(self.u / 2)
        r = 1 + self.v * W_HALF * ch
        self.P0 = np.stack([r * cu, r * su, self.v * W_HALF * sh], 1).astype(F32)
        dv_ = np.stack([W_HALF * ch * cu, W_HALF * ch * su, W_HALF * sh], 1)
        du_ = np.stack([-r * su - 0.5 * self.v * W_HALF * sh * cu,
                        r * cu - 0.5 * self.v * W_HALF * sh * su,
                        0.5 * self.v * W_HALF * ch], 1)
        n = np.cross(du_, dv_)
        self.N0 = (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)).astype(F32)
        if lookup:                                   # nearest water cell; going round the twist flips the band
            raw = np.rint(self.u / (2 * math.pi) * NU).astype(np.int64)
            wrap = raw >= NU
            iv_ = np.clip(np.rint((self.v + 1) / 2 * (NV - 1)).astype(np.int64), 0, NV - 1)
            self.iu = raw % NU
            self.iv = np.where(wrap, NV - 1 - iv_, iv_)
            self.sign = np.where(wrap, -1.0, 1.0).astype(F32)

# dense glowing surface
_iu, _iv = np.meshgrid(np.arange(NU), np.arange(NV), indexing="ij")
_u = ((_iu + rng.uniform(-0.4, 0.4, _iu.shape)) * (2 * math.pi / NU)).ravel()
_v = np.clip((_iv / (NV - 1) * 2 - 1) + rng.uniform(-0.4, 0.4, _iv.shape) * (2 / (NV - 1)), -1, 1).ravel()
SURF = Pts(_u, _v, lookup=False)

# the grid: lines along the band + rungs across it
_gu, _gv, _sa, _sb, _n = [], [], [], [], 0
def _add_line(uu, vv):
    global _n
    _gu.append(uu); _gv.append(vv)
    idx = np.arange(_n, _n + len(uu) - 1)
    _sa.append(idx); _sb.append(idx + 1)
    _n += len(uu)

for _vv in np.linspace(-1, 1, GRID_LAT):
    _add_line(np.linspace(0, 2 * math.pi, GRID_U + 1), np.full(GRID_U + 1, _vv))
for _k in range(GRID_RUNGS):
    _add_line(np.full(GRID_V, 2 * math.pi * _k / GRID_RUNGS), np.linspace(-1, 1, GRID_V))
GRID = Pts(np.concatenate(_gu), np.concatenate(_gv))
GSA, GSB = np.concatenate(_sa), np.concatenate(_sb)

# ---------------- water: a wave simulation living on the band ----------------
class Water:
    def __init__(self):
        self.h = np.zeros((NU, NV), F32)
        self.o = np.zeros((NU, NV), F32)
        self.g = np.zeros((NU, NV), F32)

    def step(self):
        h, o = self.h, self.o
        up = np.roll(h, -1, 0); up[-1] = -h[0, ::-1]          # round the twist: v flips and so does the normal
        dn = np.roll(h, 1, 0);  dn[0] = -h[-1, ::-1]
        lf = np.empty_like(h); lf[:, 1:] = h[:, :-1]; lf[:, 0] = h[:, 0]
        rt = np.empty_like(h); rt[:, :-1] = h[:, 1:]; rt[:, -1] = h[:, -1]
        new = (2 * h - o + C2 * (up + dn + lf + rt - 4 * h)) * DAMP
        np.clip(new, -2, 2, out=new)
        self.o, self.h = h, new
        self.g = np.abs(up - dn) + np.abs(rt - lf)            # slope -> sparkle

    def drop(self, cu_, cv_, strength, radius=10):
        k = np.arange(-radius, radius + 1)
        g = np.exp(-(k ** 2) / (2 * (radius / 2.2) ** 2))
        vs = cv_ + k
        ok = (vs >= 0) & (vs < NV)
        vv, gv = vs[ok], g[ok]
        for du, gu in zip(k, g):
            a = cu_ + int(du)
            if 0 <= a < NU:
                self.h[a, vv] += (gu * gv * strength).astype(F32)
            else:                                             # crossed the twist
                self.h[a % NU, NV - 1 - vv] -= (gu * gv * strength).astype(F32)

# ---------------- helpers ----------------
def rotation(yaw, tilt):
    cy, sy, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], F32)
    rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]], F32)
    return rx @ ry

def heartbeat(phase):
    """'lub-dub' pulse, phase 0..1."""
    d = min(phase, 1 - phase)
    return math.exp(-(d / 0.07) ** 2) + 0.55 * math.exp(-((phase - 0.26) / 0.09) ** 2)

def place(ps, hv, t, amp, swell, R, S, w, h):
    """Displace (ripples, vibration, swell), rotate and project a point set."""
    micro = 0.0025 * np.sin(ps.u * 37 + t * 61) * np.sin(ps.v * 11 + t * 43)       # constant tiny shimmer
    vib = amp * 0.03 * np.sin(ps.u * 16 + t * 75) + np.random.normal(0, 0.008 * amp, ps.u.shape).astype(F32)
    P = (ps.P0 + ps.N0 * (hv * DISP + micro + vib)[:, None]) * swell
    Pr, Nr = P @ R.T, ps.N0 @ R.T
    f = CAM / (CAM + Pr[:, 2])
    return Pr, Nr, w / 2 + Pr[:, 0] * f * S, h / 2 - Pr[:, 1] * f * S

def lens(X, Y, mx, my, amt, sig):
    dx, dy = X - mx, Y - my
    wg = amt * np.exp(-(dx * dx + dy * dy) / (2 * sig * sig))
    return X + dx * wg, Y + dy * wg

def light(Nr, Pr, hv, gv, col, hl, base, k_diff, k_rim):
    diff = np.abs(Nr @ LIGHT)
    rim = (1 - np.abs(Nr[:, 2])) ** 2.2
    spec = np.abs(Nr @ HALF) ** 36
    crest = np.clip(np.abs(hv) * 2.2, 0, 1)
    spark = np.clip(gv * 5, 0, 1)
    inten = base + k_diff * diff + k_rim * rim + 0.8 * crest
    high = spec + 0.7 * spark + 0.5 * crest
    depth = np.clip(0.62 - 0.30 * Pr[:, 2], 0.25, 1.0)
    return (col[None, :] * inten[:, None] + hl[None, :] * high[:, None]) * depth[:, None]

def splat(x, y, rgb, w, h):
    """Additively draw points into a (w, h, 3) image."""
    ix, iy = x.astype(np.int32), y.astype(np.int32)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    idx = ix[ok] * h + iy[ok]
    img = np.empty((w * h, 3), F32)
    for c in range(3):
        img[:, c] = np.bincount(idx, weights=rgb[ok, c], minlength=w * h)
    return img.reshape(w, h, 3)

def line_points(X, Y, rgb):
    """Turn the grid's segments into continuous lines (any window size)."""
    ax, ay, bx, by = X[GSA], Y[GSA], X[GSB], Y[GSB]
    seglen = np.hypot(bx - ax, by - ay)
    K = int(np.clip(np.ceil(seglen.max()), 2, 12))
    tt = (np.arange(K, dtype=F32) / K)[None, :]
    px = (ax[:, None] + (bx - ax)[:, None] * tt).ravel()
    py = (ay[:, None] + (by - ay)[:, None] * tt).ravel()
    wgt = np.clip(seglen / K, 0.25, 1.0)
    col = (rgb[GSA] + rgb[GSB]) * 0.5 * wgt[:, None]
    return px, py, np.repeat(col, K, axis=0)

def glow(layer, size_div, strength):
    w, h = layer.get_size()
    small = pygame.transform.smoothscale(layer, (max(1, w // size_div), max(1, h // size_div)))
    big = pygame.transform.smoothscale(small, (w, h))
    k = int(255 * max(0.0, min(1.0, strength)))
    big.fill((k, k, k), special_flags=pygame.BLEND_RGB_MULT)
    return big

STATE_SPEED = {"sleep": 0.10, "idle": 0.28, "listening": 0.42, "thinking": 1.0, "speaking": 0.38}
STATE_BPM = {"sleep": 32, "idle": 58, "listening": 68, "thinking": 108, "speaking": 76}

# ---------------- main ----------------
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
    pygame.display.set_mode((460, 460), flags)
    pygame.display.set_caption("UV")
    clock = pygame.time.Clock()
    water, layer = Water(), None

    show_grid = "--nogrid" not in sys.argv
    state, focus = "idle", False
    level = last_level = 0.0
    amp = angle = 0.0
    speed, bright, mix, bpm, phase = 0.3, 1.0, 0.0, 58.0, 0.0
    yaw_off = tilt_off = hover = 0.0
    mx, my = pmx, pmy = pygame.mouse.get_pos()
    last_idle_drop = 0.0
    t0 = time.time()

    while True:
        dt = min(clock.tick(45) / 1000, 0.05)
        t = time.time() - t0
        clicked = False

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.MOUSEBUTTONDOWN:
                clicked = True
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    return
                if e.key == pygame.K_f:
                    focus = not focus
                if e.key == pygame.K_g:
                    show_grid = not show_grid
                if e.key == pygame.K_SPACE:
                    state = "idle" if state == "speaking" else "speaking"

        while True:                                       # messages from uv.py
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

        screen = pygame.display.get_surface()
        w, h = screen.get_size()
        if layer is None or layer.get_size() != (w, h):
            layer = pygame.Surface((w, h))

        # ---- animation values ----
        mix += ((1.0 if focus else 0.0) - mix) * min(1, dt * 4)
        col, hl = BLUE + (RED - BLUE) * mix, BLUE_HL + (RED_HL - BLUE_HL) * mix
        speed += (STATE_SPEED.get(state, 0.3) - speed) * min(1, dt * 3)
        angle += speed * dt
        bright += ((0.35 if state == "sleep" else 1.0) - bright) * min(1, dt * 3)
        amp_t = (level if t - last_level < 0.4 else 0.5 + 0.25 * math.sin(t * 9)) if state == "speaking" else 0.0
        amp += (amp_t - amp) * min(1, dt * 16)

        bpm += (STATE_BPM.get(state, 58) - bpm) * min(1, dt * 2)
        phase += bpm / 60 * dt
        onset = phase >= 1.0
        phase %= 1.0
        beat = heartbeat(phase) * (0.35 if state == "sleep" else 1.0)

        # ---- mouse ----
        pmx, pmy = mx, my
        mx, my = pygame.mouse.get_pos()
        inside = pygame.mouse.get_focused()
        mspeed = math.hypot(mx - pmx, my - pmy) / max(dt, 1e-3)
        hover += ((1.0 if inside else 0.0) - hover) * min(1, dt * 6)
        yaw_off += ((((mx - w / 2) / w) * 0.9 if inside else 0.0) - yaw_off) * min(1, dt * 3)
        tilt_off += ((((my - h / 2) / h) * 0.5 if inside else 0.0) - tilt_off) * min(1, dt * 3)

        # ---- geometry: water + vibration + heartbeat swell, for surface and grid ----
        for _ in range(SUBSTEPS):
            water.step()
        hf, gf = water.h.ravel(), water.g.ravel()
        swell = 1 + 0.05 * beat + 0.01 * math.sin(t * 1.3)
        R = rotation(angle + yaw_off, 1.0 + 0.12 * math.sin(t * 0.4) + tilt_off)
        S = min(w, h) * 0.30
        Pr, Nr, X, Y = place(SURF, hf, t, amp, swell, R, S, w, h)
        if show_grid:
            hg = GRID.sign * water.h[GRID.iu, GRID.iv]
            gg = water.g[GRID.iu, GRID.iv]
            Prg, Nrg, Xg, Yg = place(GRID, hg, t, amp, swell, R, S, w, h)

        # ---- interaction: find the band point under the pointer ----
        if inside:
            d2 = (X - mx) ** 2 + (Y - my) ** 2
            cand = np.flatnonzero(d2 < (0.05 * min(w, h)) ** 2)
            if cand.size:
                k = int(cand[np.argmin(Pr[cand, 2])])
                cu_, cv_ = divmod(k, NV)
                if clicked:
                    water.drop(cu_, cv_, 2.2, 14)
                elif mspeed > 60:
                    water.drop(cu_, cv_, min(1.0, mspeed / 1200) * 0.9 + 0.05, 10)
        if hover > 0.01:                                   # watery lens around the pointer
            X, Y = lens(X, Y, mx, my, hover * 0.22, S * 0.35)
            if show_grid:
                Xg, Yg = lens(Xg, Yg, mx, my, hover * 0.22, S * 0.35)

        # ---- things that disturb the water ----
        if onset:                                          # heartbeat ripple from the front of the band
            water.drop(*divmod(int(np.argmin(Pr[:, 2])), NV), 0.9 * (0.35 if state == "sleep" else 1.0), 14)
        if state == "speaking" and amp > 0.06:            # her voice shakes the water
            for _ in range(1 + int(amp * 5)):
                water.drop(int(rng.integers(NU)), int(rng.integers(NV)), 0.12 + 0.35 * amp, 8)
        if state != "sleep" and t - last_idle_drop > 1.3:  # a living, gently stirring surface
            last_idle_drop = t
            water.drop(int(rng.integers(NU)), int(rng.integers(NV)), 0.15, 12)

        # ---- lighting + drawing ----
        gain = bright * (1 + 0.6 * beat) * (1 + 0.5 * amp)
        rgb = light(Nr, Pr, hf, gf, col, hl, 0.20, 0.50, 0.70) * (gain * SURF_GAIN)
        img = splat(X, Y, rgb, w, h)
        if show_grid:
            grgb = light(Nrg, Prg, hg, gg, col * 0.65 + hl * 0.35, hl, 0.60, 0.35, 0.60) * (gain * GRID_GAIN)
            px, py, prgb = line_points(Xg, Yg, grgb)
            img += splat(px, py, prgb, w, h)
        pygame.surfarray.blit_array(layer, np.clip(img, 0, 255).astype(np.uint8))

        screen.fill((0, 0, 0))
        screen.blit(layer, (0, 0))
        screen.blit(glow(layer, 2, 0.55), (0, 0), special_flags=pygame.BLEND_RGB_ADD)                 # soft
        screen.blit(glow(layer, 4, 0.55 + 0.45 * beat), (0, 0), special_flags=pygame.BLEND_RGB_ADD)   # bloom
        screen.blit(glow(layer, 10, 0.50 + 0.50 * beat), (0, 0), special_flags=pygame.BLEND_RGB_ADD)  # aura
        pygame.display.flip()

if __name__ == "__main__":
    main()