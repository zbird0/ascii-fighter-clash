"""Per-frame code-field render for the animation (approach C, hybrid).

usage: python3 anim_code.py first last step
"""
import json
import sys

import cv2
import numpy as np
from PIL import Image

import code_render as R
import looks as Lk

from config import ANIM as A
meta = json.load(open(A + "meta.json"))
FPS, NF = meta["fps"], meta["frames"]
DUR = NF / FPS
W, H = 1080, 1920
LOOP_SPEED = 9.8          # flow speed: 9.8 * 10 s = 98 = 7 * 14  -> stream pattern is periodic over the loop
NAMES = sorted(Lk.MATS)
ALB = np.array([0.45 + 0.55 * np.sqrt(np.dot(Lk.MATS[n]["color"], [0.2126, 0.7152, 0.0722])) for n in NAMES] + [0.0])
LC = np.array([-0.45, 0.55, 0.7]); LC /= np.linalg.norm(LC)


def load_frame(i, base=None):
    pre = (base or A) + "pass/f%03d" % i
    def rd(k):
        a = np.asarray(Image.open(pre + "_" + k + ".png"), np.float64)
        a = a / (65535.0 if a.max() > 255 else 255.0)
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST)
    nrm = rd("normal")[..., :3] * 2 - 1
    nrm[..., 2] *= -1                      # Blender camera space: make +z face the camera
    dep = rd("depth"); dep = (dep[..., 0] if dep.ndim == 3 else dep) * 20.0
    pb = (rd("position")[..., :3] - np.array([0.5, 0.5, 0.25])) / 0.1
    pos = np.stack([pb[..., 0], pb[..., 2], -pb[..., 1]], -1)
    idp = cv2.resize(np.asarray(Image.open(pre + "_id.png").convert("RGB"), np.float64) / 255, (W, H), interpolation=cv2.INTER_NEAREST)
    return nrm, dep, pos, idp


# ---------- stable surface samples (barycentric, from frame 0) ----------
def make_samples(n=70000, seed=5):
    rng = np.random.RandomState(seed)
    f0 = np.load(A + "mesh/f000.npz")
    items, areas = [], []
    for name, info in meta["pieces"].items():
        F = np.load(info["F"]); T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
        V = f0[name].astype(np.float64)
        ar = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
        items.append((name, T, ar)); areas.append(ar.sum())
    areas = np.array(areas)
    cnt = rng.multinomial(n, areas / areas.sum())
    S = []
    for (name, T, ar), c in zip(items, cnt):
        if c == 0:
            continue
        ti = rng.choice(len(T), c, p=ar / ar.sum())
        uv = rng.random_sample((c, 2)); fl = uv.sum(1) > 1; uv[fl] = 1 - uv[fl]
        S.append((name, T[ti], uv, 0 if name.startswith("kai") else 1))
    return S


def eval_samples(S, frame):
    d = np.load(A + "mesh/f%03d.npz" % (frame % NF))
    P, N, FG = [], [], []
    for name, T, uv, fi in S:
        V = d[name].astype(np.float64)
        a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        P.append(a * (1 - uv.sum(1))[:, None] + b * uv[:, :1] + c * uv[:, 1:])
        n = np.cross(b - a, c - a); N.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
        FG.append(np.full(len(T), fi))
    return np.concatenate(P), np.concatenate(N), np.concatenate(FG), None


# ---------- events ----------
def event_ages(t):
    out = []
    for e in meta["events"]:
        te, kind, who = e[0], e[1], e[2]
        for shift in (0.0, DUR, -DUR):
            age = t - (te + shift)
            if 0 <= age < 1.4:
                out.append((age, kind, who, te))
    return out


def fist_at(frame, who, hand="R"):
    return np.array(meta["fists"][frame % NF][who][hand])


def vfx(cam, dep, t, frame, rng_seed=3, events=True):
    X, Y, Z, C, RG, SZ = [], [], [], [], [], []

    def add(Pp, chars, rgb, size_mult, occl=True):
        x, y, z = cam.project(Pp)
        xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
        ok = (z > 0.05) & (x >= -30) & (x < W + 30) & (y >= -30) & (y < H + 30)
        if occl:
            ok &= (dep[yi, xi] <= 0) | (z <= dep[yi, xi] + 0.02)
        X.append(x[ok]); Y.append(y[ok]); Z.append(z[ok]); C.extend([chars[i] for i in np.nonzero(ok)[0]])
        RG.append(np.asarray(rgb)[ok]); SZ.append(np.clip(np.asarray(size_mult)[ok] * 1.5 / z[ok], 6, 40))

    for age, kind, who, te in (event_ages(t) if events else []):
        rng = np.random.RandomState(int(te * 100) + 7)
        big = kind == "clash"
        n = 620 if big else 160
        fe = int(round(te * FPS)) % NF
        c0 = R.CONTACT if big else (fist_at(fe, "kai" if who == "rho" else "rho") * 0.5 + fist_at(fe, "kai" if who == "rho" else "rho") * 0.5)
        d = rng.normal(size=(n, 3)); d[:, 1] *= 0.6; d /= np.linalg.norm(d, axis=1, keepdims=True)
        sp = rng.uniform(1.0, 4.4 if big else 2.2, n) * rng.random_sample(n) ** 0.35
        drag = (1 - np.exp(-age * 3.0)) / 3.0                     # decelerating flight
        Pp = c0 + d * (sp * drag)[:, None] - np.array([0, 1, 0]) * 0.6 * age * age
        k = np.clip(age / (1.1 if big else 0.6), 0, 1)
        live = rng.random_sample(n) > k ** 1.5
        side = np.where(d[:, 0] < 0, "kai", "rho")
        rgb = np.array([R.grad(R.PAL[s_], 1.0 - 0.45 * kk) for s_, kk in zip(side, np.full(n, k))]) * (1 - 0.6 * k)
        if age < 0.06:
            rgb[sp * drag < 0.05] = 255
        chars = [rng.choice(list("01#@%&*+")) for _ in range(n)]
        sel = np.nonzero(live)[0]
        add(Pp[sel], [chars[i] for i in sel], rgb[sel], (11 + 12 * (1 - k)) * np.ones(len(sel)), occl=False)
        if big:   # fragments of the fists' code thrown off, falling back (re-assembly handled by dispersal decay)
            for sgn, key in ((-1, "kai"), (1, "rho")):
                m = 220
                dd = rng.normal(size=(m, 3)); dd[:, 0] = -sgn * np.abs(dd[:, 0]) * 0.3 + dd[:, 0] * 0.2
                dd /= np.linalg.norm(dd, axis=1, keepdims=True)
                out = np.sin(np.clip(age / 0.9, 0, 1) * np.pi)       # fly out then come back
                Pp = R.CONTACT + np.array([sgn * 0.06, 0, 0]) + rng.normal(0, 0.035, (m, 3)) + dd * (rng.uniform(0.05, 0.4, m) * out)[:, None]
                add(Pp, [rng.choice(list("01/\\|+:")) for _ in range(m)], R.grad(R.PAL[key], rng.uniform(0.6, 0.95, m)) * (0.4 + 0.6 * out),
                    11 * np.ones(m), occl=False)
    # fist trails from the real fist path
    rng = np.random.RandomState(11)
    for who in (("kai", "rho") if events else ()):
        for hand in ("R", "L"):
            path = np.array([fist_at(frame - k, who, hand) for k in range(0, 6)])
            spd = np.linalg.norm(path[0] - path[1]) * FPS
            if spd < 1.6:
                continue
            m = 60
            u = rng.random_sample(m)
            seg = np.clip((u * (len(path) - 1)).astype(int), 0, len(path) - 2)
            fr = u * (len(path) - 1) - seg
            Pp = path[seg] * (1 - fr[:, None]) + path[seg + 1] * fr[:, None] + rng.normal(0, 0.015, (m, 3))
            fade = (1 - u) * np.clip((spd - 1.6) / 2.5, 0, 1)
            add(Pp, [rng.choice(list("-=~")) for _ in range(m)], R.grad(R.PAL[who], 0.4 + 0.55 * fade) * fade[:, None] ** 0.5, 8 + 8 * fade)
    # ambient dust, periodic drift
    rng = np.random.RandomState(21)
    n = 300
    base = np.stack([rng.uniform(-2.2, 2.2, n), rng.uniform(0.1, 2.6, n), rng.uniform(-2.2, 2.2, n)], 1)
    ph = rng.uniform(0, 2 * np.pi, (n, 3))
    Pp = base + 0.12 * np.sin(2 * np.pi * t / DUR * np.array([1, 2, 1]) + ph)
    side = np.where(Pp[:, 0] < 0, "kai", "rho")
    rgb = np.array([R.grad(R.PAL[s_], 0.45) for s_ in side]) * rng.uniform(0.3, 0.75, (n, 1))
    add(Pp, [rng.choice(list(".:+01")) for _ in range(n)], rgb, 9 * np.ones(n))
    cat = lambda L: np.concatenate(L) if L else np.zeros(0)
    return cat(X), cat(Y), cat(Z), C, (np.concatenate(RG) if RG else np.zeros((0, 3))), cat(SZ)


LOOSE_DROP, LOOSE_EDGE = 0.3, 0.45


def drift(P, N, t):
    """particles float a little off the surface, periodic over the loop."""
    k = np.arange(len(P))
    h = R.h3(k * 0.37, k * 1.13, 2.0)
    off = 0.012 + 0.05 * h ** 2 * (0.5 + 0.5 * np.sin(2 * np.pi * t / DUR * (1 + (k % 3)) + h * 6.28))
    return P + N * off[:, None]


def render_frame(i, S):
    t = i / FPS
    nrm, dep, pos, idp = load_frame(i)
    obj = dep > 1e-3
    mat, names = R.material_map(idp, obj)
    fig = R.fighter_pixels(mat, names)
    diff = np.clip((nrm * LC).sum(-1), 0, 1)
    rim = np.clip(1 - np.abs(nrm[..., 2]), 0, 1) ** 2.2
    alb = ALB[np.where(mat >= 0, mat, len(NAMES))]
    tone = np.clip(0.24 + 0.95 * diff * alb + 0.45 * rim, 0, 1.15) * obj
    # impact flash + dispersal envelope
    flash, disp = 0.0, 0.0
    for age, kind, who, te in event_ages(t):
        if kind == "clash":
            flash = max(flash, np.exp(-age / 0.15))
            disp = max(disp, 0.4 * np.exp(-age / 0.5) * min(1, age / 0.04 + 0.3))
    if flash > 0:
        dc = np.linalg.norm(pos - R.CONTACT, axis=-1)
        tone = np.clip(tone + flash * 0.9 * np.exp(-dc / 0.3) * obj, 0, 1.2)
    P = (None, nrm, dep, pos, idp, obj, mat, names, tone, rim, fig)
    tl = (t % DUR)
    base, _ = R.surface_grid(P, tl, 150, brightness=1.0, disperse=disp, dropout=LOOSE_DROP, edge_keep=LOOSE_EDGE)
    img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
    cam = R.Cam(meta["cams"][i], W, H)
    Pp, Nn, FG, _ = eval_samples(S, i)
    Pp = drift(Pp, Nn, tl)
    x0, y0, z0 = cam.project(Pp)
    xi, yi = np.clip(x0.astype(int), 0, W - 1), np.clip(y0.astype(int), 0, H - 1)
    rs = np.random.RandomState(6).random_sample(len(Pp))
    lit = (((rim[yi, xi] > 0.5) | (tone[yi, xi] > 1.0)) & (rs < 0.4)) | (rs < 0.12)
    near_hit = (np.linalg.norm(Pp - R.CONTACT, axis=1) < max(disp, 0.01)) if disp > 0 else np.zeros(len(Pp), bool)
    x, y, z, c, r, s = R.surface_particles((Pp, Nn, FG, None), cam, dep, tone, tl, n_keep_mask=lit | near_hit,
                                           size_scale=1.05, dim=1.1, disperse=disp, rim=rim)
    R.draw_glyphs(img, x, y, z, c, r, s, cell=13)
    x, y, z, c, r, s = vfx(cam, dep, t, i)
    if len(x):
        R.draw_glyphs(img, x, y, z, c, r, s, cell=7)
    img = R.glow(img, strength=0.3)
    img.save(A + "code/f%03d.png" % i)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def render_spawn(k, S, base, t_cam, p, out, outward=False):
    """formation (p 0->1) or dissolution (p 1->0, outward=True): code flies in and knits the fighters."""
    nrm, dep, pos, idp = load_frame(k, base)
    obj = dep > 1e-3
    mat, names = R.material_map(idp, obj)
    fig = R.fighter_pixels(mat, names)
    diff = np.clip((nrm * LC).sum(-1), 0, 1)
    rim = np.clip(1 - np.abs(nrm[..., 2]), 0, 1) ** 2.2
    alb = ALB[np.where(mat >= 0, mat, len(NAMES))]
    tone = np.clip(0.24 + 0.95 * diff * alb + 0.45 * rim, 0, 1.15) * obj
    pk, pr = ease(p / 0.8), ease((p - 0.2) / 0.8)
    P_ = (None, nrm, dep, pos, idp, obj, mat, names, tone, rim, fig)
    meta_c = json.load(open(base + "meta.json"))["cams"][k]
    cam = R.Cam(meta_c, W, H)
    if max(pk, pr) > 0.3:
        g, _ = R.surface_grid(P_, t_cam % DUR, 150, brightness=1.0, dropout=LOOSE_DROP, edge_keep=LOOSE_EDGE,
                              reveal=((pk - 0.3) / 0.7, (pr - 0.3) / 0.7))
        img = Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8))
    else:
        img = Image.new("RGB", (W, H))
    Pt, Nn, FG, _ = eval_samples(S, 0)
    Pt = drift(Pt, Nn, t_cam % DUR)
    n = len(Pt)
    idx = np.arange(n)
    h1, h2, h3_ = R.h3(idx * 0.71, idx * 1.7, 1.0), R.h3(idx * 1.3, idx * 0.4, 2.0), R.h3(idx * 0.9, idx * 2.1, 3.0)
    pf = np.where(FG == 0, pk, pr)
    delay = h1 * 0.55
    a = ease((pf - delay) / 0.45)
    centre = np.where(FG[:, None] == 0, np.array([-0.55, 1.0, 0.0]), np.array([0.55, 1.0, 0.0]))
    ang0 = h2 * 2 * np.pi
    rad = 1.0 + 1.4 * h3_
    start = centre + np.stack([np.cos(ang0) * rad, (h3_ - 0.5) * 2.4 + (0.9 if outward else 0.0), np.sin(ang0) * rad], 1)
    swirl = (1 - a) * (2.6 if not outward else -2.0)
    rel = Pt - centre
    c, s_ = np.cos(swirl), np.sin(swirl)
    rot = np.stack([rel[:, 0] * c - rel[:, 2] * s_, rel[:, 1], rel[:, 0] * s_ + rel[:, 2] * c], 1) + centre
    Pp = start * (1 - a[:, None]) + rot * a[:, None]
    show = (a > 0.001) & (R.h3(idx * 2.3, idx * 0.11, 4.0) < 0.16 + 0.26 * a)
    x, y, z = cam.project(Pp)
    xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
    landed = a > 0.995
    vis = show & (z > 0.05) & (~landed | (dep[yi, xi] <= 0) | (z <= dep[yi, xi] + 0.04))
    vis &= (~landed) | (R.h3(idx * 0.5, idx * 3.3, 6.0) < 0.3)
    sel = np.nonzero(vis)[0]
    bright = np.clip(0.3 + 0.7 * np.sin(np.pi * a[sel]) * (0.4 + 0.6 * a[sel]), 0, 1)
    rgb = np.zeros((len(sel), 3))
    for f_, kk in (("kai", 0), ("rho", 1)):
        m = FG[sel] == kk
        rgb[m] = R.grad(R.PAL[f_], np.clip(bright[m] * 0.92, 0, 1))
    hot = (a[sel] > 0.55) & (a[sel] < 0.95)
    rgb[hot] = np.minimum(255, rgb[hot] * 0.5 + 140)
    chars = [R.BUCKETS[5 + (j % 3)][int(R.h3(j, 1.0, 9.0) * len(R.BUCKETS[5 + (j % 3)]))] for j in sel]
    size = np.clip(15 * 1.5 / z[sel] * (0.8 + 0.5 * (1 - a[sel])), 6, 30)
    R.draw_glyphs(img, x[sel], y[sel], z[sel], chars, rgb, size, cell=8)
    xa, ya, za, ca, ra, sa = vfx(cam, dep, t_cam % DUR, 0, events=False)          # ambient dust only (no events at t<0 window)
    if len(xa):
        R.draw_glyphs(img, xa, ya, za, ca, ra, sa, cell=7)
    R.glow(img, strength=0.32).save(out)


if __name__ == "__main__":
    import os
    import time
    os.makedirs(A + "code", exist_ok=True)
    a, b, st = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    S = make_samples()
    t0 = time.time()
    for i in range(a, b + 1, st):
        render_frame(i, S)
        print("code", i, round(time.time() - t0, 1), flush=True)
