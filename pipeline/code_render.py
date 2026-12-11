"""Code-field renderer: the fighters look like they are made of live, flowing code glyphs.

A  surface flow   : glyph grid anchored to world-space surface positions; code streams flow down the surface over time.
B  3D particles   : glyphs sampled on the mesh surfaces, projected with the real camera, sized/brightened by depth.
C  hybrid         : A on the surfaces + B particles on silhouettes and lit areas.
All: 3D impact burst (code scattering from the fists), fist trails, sparse ambient code dust. Pure black background.

Inputs: Blender passes (beauty / normal / depth / id / position) for a camera + the posed meshes (npz) + camera json.
Glyph helpers (grid, atlas, Sobel edges, edge thinning, edge glyphs) live in glyphs.py.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import FONT as _FONT, OUT as _OUT
from glyphs import GlyphAtlas, Grid, cell_size, edge_chars, edges, thin_edges  # noqa: E402

import looks as Lk  # noqa: E402

OUT = _OUT + os.sep
FONT = _FONT
# code glyphs by visual density
BUCKETS = [" ", ".", ":", "+*:", "01+*", "01/\\|", "%&01", "#@%"]
PAL = {   # electric blue / vivid orange-gold, both to white light
    "kai": [(0.0, (0, 14, 60)), (0.3, (0, 70, 220)), (0.55, (0, 150, 255)), (0.78, (60, 215, 255)), (0.92, (190, 245, 255)), (1.0, (255, 255, 255))],
    "rho": [(0.0, (60, 8, 0)), (0.3, (210, 60, 0)), (0.55, (255, 120, 0)), (0.78, (255, 185, 30)), (0.92, (255, 235, 170)), (1.0, (255, 255, 255))],
}
CONTACT = np.array([0.0, 1.285, 0.0])


def grad(stops, t):
    t = np.clip(t, 0, 1)
    xs = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops], np.float64)
    return np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], -1)


def h3(a, b, c):
    v = np.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453
    return v - np.floor(v)


def pick(bucket_idx, r):
    """glyph from density bucket using random r in [0,1)."""
    out = np.empty(bucket_idx.shape, np.uint32)
    for k, chars in enumerate(BUCKETS):
        m = bucket_idx == k
        if m.any():
            codes = np.array([ord(c) for c in chars], np.uint32)
            out[m] = codes[np.minimum((r[m] * len(chars)).astype(int), len(chars) - 1)]
    return out


# ---------------- passes & camera ----------------
def load_passes(prefix):
    def rd(name, n=3):
        a = np.asarray(Image.open(prefix + "_" + name + ".png"), np.float64)
        a = a / (65535.0 if a.max() > 255 else 255.0)
        return a[..., :n] if a.ndim == 3 else a
    beauty = np.asarray(Image.open(prefix + "_beauty.png").convert("RGB"), np.float64) / 255
    nrm = rd("normal") * 2 - 1
    dep = rd("depth"); dep = (dep[..., 0] if dep.ndim == 3 else dep) * 20.0
    pos_b = (rd("position") - np.array([0.5, 0.5, 0.25])) / 0.1          # blender coords
    pos = np.stack([pos_b[..., 0], pos_b[..., 2], -pos_b[..., 1]], -1)  # -> ours (Y up)
    idp = np.asarray(Image.open(prefix + "_id.png").convert("RGB"), np.float64) / 255
    return beauty, nrm, dep, pos, idp


def material_map(idp, obj):
    names = sorted(Lk.MATS)
    cols = np.array([Lk.MATS[n]["id"] for n in names])
    m = ((idp[..., None, :] - cols[None, None]) ** 2).sum(-1).argmin(-1)
    m[~obj] = -1
    return m, names


class Cam:
    def __init__(self, c, W, H):
        self.loc = np.asarray(c["loc"], float); tgt = np.asarray(c["target"], float)
        f = tgt - self.loc; self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0, 1, 0]); self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.s = H / 36.0 * c["lens"]; self.W, self.H = W, H

    def project(self, P):
        d = P - self.loc
        z = d @ self.f
        x = self.W / 2 + (d @ self.r) / np.maximum(z, 1e-3) * self.s
        y = self.H / 2 - (d @ self.u) / np.maximum(z, 1e-3) * self.s
        return x, y, z


# ---------------- shading shared by A/B/C ----------------
def tone_field(beauty, nrm, obj):
    lum = (beauty * [0.2126, 0.7152, 0.0722]).sum(-1)
    ref = np.percentile(lum[obj], 97) if obj.any() else 1
    t = np.clip(lum / max(ref, 1e-3), 0, 1) ** 0.8
    rim = np.clip(1 - np.abs(nrm[..., 2]), 0, 1) ** 2.2
    return np.clip(0.16 + 0.84 * t + 0.35 * rim, 0, 1.15), rim


def fighter_pixels(mat, names):
    f = np.array([{"kai": 0, "rho": 1}.get(Lk.fighter_of(n), 2) for n in names] + [2])
    return f[mat]


# ---------------- A: surface-anchored flowing code grid ----------------
def surface_grid(P, t, cols_target=120, brightness=1.0, disperse=0.0, dropout=0.0, edge_keep=1.0, reveal=None):
    beauty, nrm, dep, pos, idp, obj, mat, names, tone, rim, fig = P
    H, W = dep.shape
    font_px = max(6, int(round(W / cols_target / 0.6 / 1.15)))
    cw, ch = cell_size(font_px, 0.6)
    cols, rows = W // cw, H // ch

    def cell(a, how="mean"):
        b = a[:rows * ch, :cols * cw].reshape((rows, ch, cols, cw) + a.shape[2:])
        return b.mean(axis=(1, 3)) if how == "mean" else b.min(axis=(1, 3))
    cov = cell(obj.astype(float))
    w = np.maximum(cov, 1e-6)
    cpos = cell(pos * obj[..., None]) / w[..., None]
    ctone = cell(tone * obj) / w
    crim = cell(rim * obj) / w
    cdep = cell(np.where(obj, dep, 99.0), "min")
    figc = cell(np.where(fig == 0, 1.0, 0.0)) / w
    cfig = np.where(cov < 0.05, 2, np.where(figc > 0.5, 0, 1))
    # surface coordinates (world, so the pattern sticks to the body while the camera moves)
    D = 26.0                                         # glyph cells per metre on the surface
    qx, qz = np.floor(cpos[..., 0] * D), np.floor(cpos[..., 2] * D)
    s = cpos[..., 1] * D                             # flow along world height (code streams run down the body)
    speed = 9.8                                       # 9.8 * 10 s = 98 = 7 * 14 -> periodic over a 10 s loop
    lane = h3(qx, qz, 3.1)
    mult = (4 + np.floor(lane * 7)) / 7.0              # per-lane speed, multiples of 1/7 keep the loop seamless
    flow = s + t * speed * mult + lane * 40
    head = flow % 14.0 / 14.0                          # 0 = head of a stream
    stream_b = np.clip(1.0 - head * 1.6, 0.25, 1.0) + (head < 0.06) * 0.6
    step = np.floor(flow) % 14
    r = h3(qx, qz, step)
    near = np.clip((np.percentile(cdep[cov > 0.3], 95) - cdep) / 1.2, 0, 1) if (cov > 0.3).any() else 0
    b = np.clip(ctone * (0.55 + 0.45 * stream_b) * (0.78 + 0.32 * near) * brightness, 0, 1.2)
    bucket = np.clip((b * (len(BUCKETS) - 1) + 0.35).astype(int), 1, len(BUCKETS) - 1)
    codes = pick(bucket, r)
    codes[cov < 0.2] = 0
    rgb = np.zeros((rows, cols, 3))
    for f, k in (("kai", 0), ("rho", 1)):
        m = cfig == k
        rgb[m] = grad(PAL[f], np.clip(b[m] * 0.8, 0, 0.8) + 0.12 * crim[m])
    dist = np.linalg.norm(cpos - CONTACT, axis=-1)
    gone = (dist < disperse) & (h3(qx, qz, 9.0) > (dist / max(disperse, 1e-6)) ** 0.7)
    codes[gone] = 0
    if dropout > 0:                                   # looser form: stable holes in the surface code
        codes[h3(qx, np.floor(cpos[..., 1] * D), 5.5) < dropout] = 0
    if reveal is not None:                            # spawn: cells appear as their code arrives
        pf = np.where(cfig == 0, reveal[0], reveal[1])
        thr = 0.35 + 0.65 * h3(qx, np.floor(cpos[..., 1] * D), 7.7)
        codes[thr > pf] = 0
        edge = (thr <= pf) & (thr > pf - 0.12)
        rgb[edge] = np.minimum(255, rgb[edge] * 0.4 + 170)
    heads = (head < 0.06) & (cov > 0.2)
    rgb[heads] = np.minimum(255, rgb[heads] * 0.5 + 150)                     # bright stream heads
    # silhouettes: bright white-ish contour glyphs
    mag, gx, gy = edges(cov, cw / ch)
    sil = thin_edges(mag, gx, gy, 0.9) & (cov > 0.1)
    dfill = np.where(cov > 0.05, cdep, 30.0)
    magd, gxd, gyd = edges(np.clip(dfill, 0, 30) * 4, cw / ch)
    occ = thin_edges(magd, gxd, gyd, 2.0) & (cov > 0.5) & ~sil
    sil &= h3(np.arange(rows)[:, None] * 1.0, np.arange(cols)[None, :] * 1.0, 2.2) < edge_keep
    if reveal is not None:
        sil &= (np.where(cfig == 0, reveal[0], reveal[1]) > 0.97)
    codes[sil] = edge_chars(gx, gy)[sil]
    for f, k in (("kai", 0), ("rho", 1)):
        m = sil & (cfig == k)
        rgb[m] = grad(PAL[f], np.full(m.sum(), 0.9))
    codes[occ] = edge_chars(gxd, gyd)[occ]
    rgb[occ] *= 0.55
    g = Grid(cols, rows); g.ch[:] = codes; g.rgb[:] = np.clip(rgb, 0, 255).astype(np.uint8)
    img = GlyphAtlas(FONT, font_px, 0.6).render(g, (0, 0, 0)).astype(np.float64) / 255
    full = np.zeros((H, W, 3)); full[:img.shape[0], :img.shape[1]] = img
    return full, (cw, ch)


# ---------------- particles (B, C, VFX) ----------------
_fonts = {}


def font(px):
    px = int(px)
    if px not in _fonts:
        _fonts[px] = ImageFont.truetype(FONT, px)
    return _fonts[px]


def thin(x, y, z, cell=9.0):
    """screen-space thinning: at most one glyph per cell (the nearest) so glyphs stay legible."""
    key = (np.floor(y / cell) * 100000 + np.floor(x / cell)).astype(np.int64)
    o = np.lexsort((z, key))
    _, first = np.unique(key[o], return_index=True)
    return o[first]


def draw_glyphs(img, x, y, z, chars, rgb, size, cell=None):
    """draw far->near; size in px. img: PIL RGB."""
    d = ImageDraw.Draw(img)
    if cell:
        k = thin(x, y, z, cell)
        x, y, z, rgb, size = x[k], y[k], z[k], rgb[k], size[k]
        chars = [chars[i] for i in k]
    order = np.argsort(-z)
    for i in order:
        if not (0 <= x[i] < img.width and 0 <= y[i] < img.height):
            continue
        sz = int(size[i])
        if sz < 5:
            continue
        d.text((x[i], y[i]), chars[i], fill=tuple(int(c) for c in rgb[i]), font=font(sz), anchor="mm")


def sample_meshes(n, seed=5):
    """area-weighted surface samples of all posed meshes -> points, normals, fighter (0 kai / 1 rho), class."""
    rng = np.random.RandomState(seed)
    ms = json.load(open(OUT + "C_meshes.json"))
    pts, nrm, fig, cls, area_all = [], [], [], [], []
    for fi, key in ((0, "kai"), (1, "rho")):
        for m in ms[key]:
            d = np.load(m["npz"]); V, F = d["V"], d["F"]
            T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
            a = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
            area = np.linalg.norm(a, axis=1)
            k = Lk.class_of(m["material"])
            pts.append((V, T, a, area)); fig.append(fi); cls.append(k); area_all.append(area.sum())
    area_all = np.array(area_all)
    counts = rng.multinomial(n, area_all / area_all.sum())
    P, N, FG, CL = [], [], [], []
    for (V, T, a, area), fi, k, c in zip(pts, fig, cls, counts):
        if c == 0:
            continue
        ti = rng.choice(len(T), c, p=area / area.sum())
        uv = rng.random_sample((c, 2)); fl = uv.sum(1) > 1; uv[fl] = 1 - uv[fl]
        p = V[T[ti, 0]] * (1 - uv.sum(1))[:, None] + V[T[ti, 1]] * uv[:, :1] + V[T[ti, 2]] * uv[:, 1:]
        nn = a[ti] / np.maximum(np.linalg.norm(a[ti], axis=1, keepdims=True), 1e-9)
        P.append(p); N.append(nn); FG.append(np.full(c, fi)); CL += [k] * c
    return np.concatenate(P), np.concatenate(N), np.concatenate(FG), np.array(CL)


def surface_particles(Pss, cam, dep, tone, t, n_keep_mask=None, size_scale=1.0, dim=1.0, seed=9, disperse=0.0, rim=None):
    P, N, FG, CL = Pss
    x, y, z = cam.project(P)
    Pd = P
    if disperse > 0:                                   # surface code near the impact is blown outward
        v = P - CONTACT; dl = np.linalg.norm(v, axis=1)
        k = np.clip(1 - dl / disperse, 0, 1) ** 1.5
        Pd = P + v / np.maximum(dl, 1e-6)[:, None] * (k * 0.22)[:, None] + np.array([0, 0.05, 0]) * k[:, None]
    H, W = dep.shape
    xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z > 0.05)
    vis = inside & (z <= dep[yi, xi] + 0.035) & (dep[yi, xi] > 0)
    if n_keep_mask is not None:
        vis &= n_keep_mask
    facing = (N @ -cam.f)
    vis &= facing > -0.05
    idx = np.nonzero(vis)[0]
    tn = tone[yi[idx], xi[idx]]
    if disperse > 0:
        x, y, z = cam.project(Pd)
    zz = z[idx]
    zref = np.percentile(zz, 50) if len(zz) else 1
    size = np.clip(14.0 * size_scale * zref / zz, 7, 21)
    near = np.clip((zref + 0.6 - zz) / 1.2, 0, 1)
    b = np.clip(tn * (0.7 + 0.35 * near) * dim, 0, 1.1)
    rng = np.random.RandomState(seed)
    ph = rng.random_sample(len(P))[idx]
    r = h3(np.floor(P[idx, 0] * 40), np.floor(P[idx, 2] * 40), np.floor(P[idx, 1] * 30 + t * 8 + ph * 30) % 80)
    bucket = np.clip((b * (len(BUCKETS) - 1) + 0.5).astype(int), 2, len(BUCKETS) - 1)
    chars = [chr(c) for c in pick(bucket, r)]
    rgb = np.zeros((len(idx), 3))
    for f, k in (("kai", 0), ("rho", 1)):
        m = FG[idx] == k
        rr = rim[yi[idx], xi[idx]][m] if rim is not None else np.zeros(m.sum())
        rgb[m] = grad(PAL[f], np.minimum(b[m], 0.78) + 0.22 * np.clip((rr - 0.45) / 0.3, 0, 1))
    return x[idx], y[idx], z[idx], chars, rgb, size


def vfx(cam, dep, age=0.11, seed=3, burst_n=520, ambient_n=320, trail=True):
    """impact burst + scattering fist code + trails + ambient dust -> particle arrays."""
    rng = np.random.RandomState(seed)
    X, Y, Z, C, R, S = [], [], [], [], [], []

    def add(P, chars, rgb, size_mult, occl=True):
        x, y, z = cam.project(P)
        H, W = dep.shape
        xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
        ok = (z > 0.05) & (x >= -20) & (x < W + 20) & (y >= -20) & (y < H + 20)
        if occl:
            ok &= (dep[yi, xi] <= 0) | (z <= dep[yi, xi] + 0.02)
        zref = 1.6
        X.append(x[ok]); Y.append(y[ok]); Z.append(z[ok]); C.extend([chars[i] for i in np.nonzero(ok)[0]])
        R.append(rgb[ok]); S.append(np.clip(size_mult[ok] * zref / z[ok], 6, 44))
    # burst: code glyphs blasting out of the contact point
    d = rng.normal(size=(burst_n, 3)); d[:, 1] *= 0.6; d /= np.linalg.norm(d, axis=1, keepdims=True)
    sp = rng.uniform(1.2, 4.6, burst_n) * (rng.random_sample(burst_n) ** 0.35)
    P = CONTACT + d * (sp * age)[:, None] + d * 0.02
    k = np.clip(sp / 4.2, 0, 1)
    side = np.where(d[:, 0] < 0, "kai", "rho")
    rgb = np.array([grad(PAL[s_], 1.0 - 0.35 * kk) for s_, kk in zip(side, k)])
    core = sp * age < 0.06
    rgb[core] = 255
    chars = [rng.choice(list("01#@%&*+")) for _ in range(burst_n)]
    add(P, chars, rgb, 9 + 10 * (1 - k), occl=True)
    # code scattering off both fists (fragments of the fist surfaces flying outward)
    for sgn, key in ((-1, "kai"), (1, "rho")):
        n = 260
        c0 = CONTACT + np.array([sgn * 0.06, 0, 0])
        dd = rng.normal(size=(n, 3)); dd[:, 0] = np.abs(dd[:, 0]) * -sgn * 0.3 + dd[:, 0] * 0.2
        dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        P = c0 + rng.normal(0, 0.035, (n, 3)) + dd * rng.uniform(0.05, 0.45, n)[:, None] * (age / 0.09)
        add(P, [rng.choice(list("01/\\|+:")) for _ in range(n)], grad(PAL[key], rng.uniform(0.6, 0.95, n)), np.full(n, 10.0))
    # fist trails: glyph streaks along the punch path behind each fist
    if trail:
        for sgn, key in ((-1, "kai"), (1, "rho")):
            n = 220
            u = rng.random_sample(n)
            P = CONTACT + np.stack([sgn * (0.12 + 0.65 * u), 0.04 * u, 0.06 * u * sgn], 1) + rng.normal(0, 0.03, (n, 3)) * (0.3 + u[:, None])
            fade = 1 - u
            add(P, [rng.choice(list("-=~>") if sgn < 0 else list("-=~<")) for _ in range(n)],
                grad(PAL[key], 0.35 + 0.6 * fade) * fade[:, None] ** 0.5, 9 + 8 * fade)
    # sparse ambient code dust drifting in the volume around the fighters
    P = np.stack([rng.uniform(-2.2, 2.2, ambient_n), rng.uniform(0.1, 2.6, ambient_n), rng.uniform(-1.8, 1.8, ambient_n)], 1)
    side = np.where(P[:, 0] < 0, "kai", "rho")
    rgb = np.array([grad(PAL[s_], 0.45) for s_ in side]) * rng.uniform(0.35, 0.8, (ambient_n, 1))
    add(P, [rng.choice(list(".:+01")) for _ in range(ambient_n)], rgb, np.full(ambient_n, 9.0))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Z), C, np.concatenate(R), np.concatenate(S)


def glow(img, strength=0.32, sigma=7):
    a = np.asarray(img, np.float64) / 255
    lum = a.max(-1)
    hot = a * np.clip((lum - 0.55) / 0.45, 0, 1)[..., None]
    small = cv2.resize(hot, (a.shape[1] // 4, a.shape[0] // 4), interpolation=cv2.INTER_AREA)
    bl = cv2.GaussianBlur(small, (0, 0), sigma / 4 * 2)
    bl = cv2.resize(bl, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray((np.clip(a + bl * strength, 0, 1) * 255).astype(np.uint8))


def render(shot, approach, t=0.4, out=None, samples=None):
    beauty, nrm, dep, pos, idp = load_passes(OUT + shot)
    H, W = dep.shape
    obj = dep > 1e-3
    mat, names = material_map(idp, obj)
    tone, rim = tone_field(beauty, nrm, obj)
    fig = fighter_pixels(mat, names)
    P = (beauty, nrm, dep, pos, idp, obj, mat, names, tone, rim, fig)
    cams = json.load(open(OUT + "V_cams.json"))
    cam = Cam(cams[shot], W, H)
    if approach == "A":
        base, _ = surface_grid(P, t, 140)
        img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
    elif approach == "B":
        img = Image.new("RGB", (W, H))
        x, y, z, c, r, s = surface_particles(samples, cam, dep, tone, t, size_scale=0.8, rim=rim)
        draw_glyphs(img, x, y, z, c, r, s, cell=10)
    else:  # C
        base, _ = surface_grid(P, t, 150, brightness=0.82, disperse=0.32)
        img = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8))
        Pp, Nn, FG, CL = samples
        x0, y0, z0 = cam.project(Pp)
        xi, yi = np.clip(x0.astype(int), 0, W - 1), np.clip(y0.astype(int), 0, H - 1)
        keep = np.random.RandomState(6).random_sample(len(Pp)) < 0.45
        lit = ((rim[yi, xi] > 0.5) | (tone[yi, xi] > 0.95)) & keep
        near_hit = np.linalg.norm(Pp - CONTACT, axis=1) < 0.32
        x, y, z, c, r, s = surface_particles(samples, cam, dep, tone, t, n_keep_mask=lit | near_hit, size_scale=1.05, dim=1.1, disperse=0.32, rim=rim)
        draw_glyphs(img, x, y, z, c, r, s, cell=13)
    x, y, z, c, r, s = vfx(cam, dep)
    draw_glyphs(img, x, y, z, c, r, s, cell=7)
    img = glow(img)
    img.save(out or OUT + "%s_%s.png" % (shot, approach))
    return img


if __name__ == "__main__":
    import time
    t0 = time.time()
    S = sample_meshes(70000)
    print("samples", len(S[0]), round(time.time() - t0, 1))
    for shot, ap in [a.split(":") for a in (sys.argv[1:] or ["V_A:A", "V_B:B", "V_C:C"])]:
        render(shot, ap, samples=S)
        print(shot, ap, round(time.time() - t0, 1), flush=True)
