"""Assemble a full anime fighter on the MakeHuman body: eyes, brows, layered hair, clothes shells, wraps, shoes.

Every piece carries skin weights (body vertex weights, or nearest-vertex / head-bone weights for new geometry),
so one Poser drives everything.
"""
import numpy as np

import body as B
import mhkit as M

SKEL, WTS = M.load_skeleton()


def _u(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def tri(F):
    F = np.asarray(F)
    return np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])


def vnormals(V, F):
    T = tri(F)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], n)
    return _u(N)


class Piece:
    def __init__(self, name, V, F, W, mat, matidx=None, matnames=None, subdiv=1, smooth=True):
        self.name, self.V, self.F, self.W, self.mat = name, V, np.asarray(F), W, mat
        self.matidx, self.matnames, self.subdiv, self.smooth = matidx, matnames, subdiv, smooth


def subset(V, F, W, face_mask, offset=0.0, N=None):
    """take faces F[face_mask] as their own mesh; push verts out along normals by `offset` (scalar or per-vertex)."""
    Fs = np.asarray(F)[face_mask]
    used = np.unique(Fs.reshape(-1))
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    Vs = V[used].copy()
    if np.any(np.asarray(offset) != 0):
        if N is None:
            N = vnormals(V, F)
        off = offset if np.isscalar(offset) else np.asarray(offset)[used]
        Vs = Vs + N[used] * (off if np.isscalar(off) else off[:, None])
    return Vs, remap[Fs], W[used], used


def boundary_verts(F):
    E = {}
    for f in np.asarray(F):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[3]), (f[3], f[0])):
            k = (min(a, b), max(a, b))
            E[k] = E.get(k, 0) + 1
    return np.unique([v for k, c in E.items() if c == 1 for v in k])


def snap(Vs, Fs, origin, normal, near=0.03):
    """flatten jagged cut edges: boundary verts within `near` of the plane are projected onto it."""
    n = _u(normal)
    bv = boundary_verts(Fs)
    d = (Vs[bv] - origin) @ n
    m = np.abs(d) < near
    Vs = Vs.copy()
    Vs[bv[m]] -= np.outer(d[m], n)
    return Vs


def nearest_weights(Vq, Vref, Wref, k=4):
    """weights for new geometry: inverse-distance mix of the k nearest reference vertices."""
    out = np.zeros((len(Vq), Wref.shape[1]))
    for i0 in range(0, len(Vq), 2048):
        q = Vq[i0:i0 + 2048]
        d = ((q[:, None, :] - Vref[None]) ** 2).sum(-1)
        idx = np.argpartition(d, k, axis=1)[:, :k]
        dd = np.take_along_axis(d, idx, 1)
        w = 1 / (np.sqrt(dd) + 1e-4); w /= w.sum(1, keepdims=True)
        out[i0:i0 + 2048] = (Wref[idx] * w[..., None]).sum(1)
    return out


def tube(path, widths, thick, sides=8, up_hint=None, twist=None):
    """swept flattened tube along `path` (n,3): ellipse widths (n,), thickness ratio; closed tip.
    up_hint (n,3): direction of the flat side normal (e.g. scalp normal)."""
    n = len(path)
    T = np.gradient(path, axis=0); T = _u(T)
    if up_hint is None:
        up_hint = np.tile([0, 1.0, 0], (n, 1))
    Nn = _u(up_hint - T * (up_hint * T).sum(-1, keepdims=True))
    Bn = np.cross(T, Nn)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = []
    for i in range(n):
        w = widths[i]
        V.append(path[i] + Bn[i] * (np.cos(ang)[:, None] * w) + Nn[i] * (np.sin(ang)[:, None] * w * thick))
    V = np.concatenate(V + [path[-1:]])
    F = []
    for i in range(n - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            F.append([a, b, b + sides, a + sides])
    tip = len(V) - 1
    for j in range(sides):                                   # cap the tip with degenerate quads
        a, b = (n - 1) * sides + j, (n - 1) * sides + (j + 1) % sides
        F.append([a, b, tip, tip])
    root = len(V)
    V = np.concatenate([V, path[:1]])
    for j in range(sides):
        a, b = j, (j + 1) % sides
        F.append([b, a, root, root])
    return V, np.array(F)


def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


class Fighter:
    def __init__(self, style):
        self.style = style
        spec = B.KAI if style == "kai" else B.RHO
        extra = [("eyes/r-eye-scale-incr.target", 0.9), ("eyes/l-eye-scale-incr.target", 0.9),
                 ("eyes/r-eye-height2-incr.target", 0.5), ("eyes/l-eye-height2-incr.target", 0.5),
                 ("chin/chin-prominent-incr.target", 0.3), ("chin/chin-width-decr.target", 0.4),
                 ("head/head-invertedtriangular.target", 0.35 if style == "kai" else 0.15),
                 ("head/head-square.target", 0.0 if style == "kai" else 0.35)]
        self.V = B.build(spec + extra)
        self.F_all = B.base()[1]
        self.groups = B.base()[2]
        self.P = M.Poser(self.V, SKEL, WTS)
        self.W = self.P.W
        self.bones = self.P.order
        self.F_body = B.body_faces()
        self.N = vnormals(self.V, self.F_body)
        self.pieces = []
        self.rng = np.random.RandomState(11 if style == "kai" else 23)
        self._build()

    # ---------- helpers ----------
    def bw(self, *names):
        """summed weight of bones whose name starts with any prefix."""
        cols = [k for k, b in enumerate(self.bones) if any(b.startswith(n) for n in names)]
        return self.W[:, cols].sum(1)

    def face_score(self, vscore, F=None):
        F = self.F_body if F is None else F
        return vscore[F].mean(1)

    def onehot(self, bone, n):
        W = np.zeros((n, len(self.bones))); W[:, self.bones.index(bone)] = 1
        return W

    def add(self, *a, **k):
        p = Piece(*a, **k)
        self.pieces.append(p)
        return p

    # ---------- build ----------
    def _build(self):
        st = self.style
        V, W, Fb = self.V, self.W, self.F_body
        G, H = self.P.solve()
        self.head_c = (H["head"] + self.P.tail("head", G, H)) / 2
        # body (skin)
        hand = self.bw("wrist", "metacarpal", "finger")
        self.add("body", V, Fb, W, "skin_" + self.style)
        # eyes (helper eyeballs): iris / pupil / sclera by direction from eyeball centre
        for side in ("l", "r"):
            Fe = B.group_faces("helper-%s-eye" % side)
            Ve, Fe2, We, used = subset(V, Fe, W, np.ones(len(Fe), bool))
            c = Ve.mean(0)
            fc = Ve[Fe2].mean(1)
            d = _u(fc - c)
            look = _u(np.array([0, -0.08, 1.0]))
            cosv = d @ look
            mi = np.where(cosv > 0.9, 2, np.where(cosv > 0.62, 1, 0))
            self.add("eye_" + side, Ve, Fe2, We, "sclera_" + st, matidx=mi, matnames=["sclera_" + st, "iris_" + st, "pupil_" + st], subdiv=2)
            self.eye_c = getattr(self, "eye_c", {}); self.eye_c[side] = c
        self._brows()
        self._hair()
        self._clothes()

    def _brows(self):
        V, Wb = self.V, self.W
        headmask = self.bw("head", "jaw", "oculi", "orbic", "temporalis", "levator", "oris", "risorius") > 0.5
        HV = V[headmask]
        for side, sg in (("l", 1), ("r", -1)):
            c = self.eye_c[side]
            n = 9
            t = np.linspace(0, 1, n)
            # angry anime brow: inner end low and close, outer end rising then dropping
            xs = c[0] + sg * (-0.017 + 0.05 * t)
            lift = 0.02 + (0.017 * t - 0.012 * t * t) * (1.0 if self.style == "kai" else 0.8)
            ys = c[1] + lift
            pts = []
            for x, y in zip(xs, ys):
                m = (np.abs(HV[:, 0] - x) < 0.006) & (np.abs(HV[:, 1] - y) < 0.006)
                z = HV[m, 2].max() if m.any() else c[2] + 0.01
                pts.append([x, y, z + 0.0015])
            pts = np.array(pts)
            width = (0.0075 - 0.004 * t) * (1.15 if self.style == "rho" else 1.0)
            Vt, Ft = tube(pts, width, 0.35, sides=8, up_hint=np.tile([0, 0, 1.0], (n, 1)))
            self.add("brow_" + side, Vt, Ft, nearest_weights(Vt, V, Wb), "brow_" + self.style, subdiv=1)

    def _scalp(self):
        """scalp = head-bone skin above the brows and behind/over the ears."""
        V, Fb = self.V, self.F_body
        ey = (self.eye_c["l"][1] + self.eye_c["r"][1]) / 2
        ez = (self.eye_c["l"][2] + self.eye_c["r"][2]) / 2
        hw = self.face_score(self.bw("head", "temporalis"))
        fc = V[Fb].mean(1)
        hair_line = ey + 0.045 + 0.03 * np.clip((fc[:, 2] - (ez - 0.05)) / 0.05, 0, 1)   # forehead hairline higher
        back = fc[:, 2] < ez - 0.075
        m = (hw > 0.6) & ((fc[:, 1] > hair_line) | (back & (fc[:, 1] > ey - 0.075)) |
                          ((np.abs(fc[:, 0]) > 0.055) & (fc[:, 1] > ey + 0.015) & (fc[:, 2] < ez - 0.03)))
        Vh, Fh2, Wh, used = subset(V, Fb, self.W, m)
        return Vh, Fh2, Wh

    def _hair(self):
        """layered anime hair: a volume shell over the skull + tapered flattened locks in 3 layers."""
        st, rng = self.style, self.rng
        Vh, Fh, Wh = self._scalp()
        hc = self.head_c
        G, H = self.P.solve()
        head_up = _u(self.P.tail("head", G, H) - H["head"])
        fwd = np.array([0, 0, 1.0])
        Nh = vnormals(Vh, Fh)
        # base volume
        cap = Vh + Nh * 0.008
        self.add("hair_cap", cap, Fh, self.onehot("head", len(cap)), "hair_" + st, subdiv=2)
        # sample roots on the cap (area-weighted)
        T = tri(Fh)
        area = np.linalg.norm(np.cross(Vh[T[:, 1]] - Vh[T[:, 0]], Vh[T[:, 2]] - Vh[T[:, 0]]), axis=1)
        allV, allF, base = [], [], 0
        nlocks = 95 if st == "kai" else 80
        tri_i = rng.choice(len(T), nlocks, p=area / area.sum())
        uv = rng.random_sample((nlocks, 2)); flip = uv.sum(1) > 1; uv[flip] = 1 - uv[flip]
        roots = Vh[T[tri_i, 0]] * (1 - uv.sum(1))[:, None] + Vh[T[tri_i, 1]] * uv[:, :1] + Vh[T[tri_i, 2]] * uv[:, 1:]
        rn = _u(roots - hc)
        order = np.argsort(rn @ head_up)                    # lower layers first, crown last (on top)
        for li, i in enumerate(order):
            r0, n0 = roots[i], rn[i]
            front = n0 @ fwd                                 # +1 forehead, -1 back of head
            up = n0 @ head_up
            side = n0[0]
            if st == "kai":
                # messy shaggy: bangs fall over the forehead, sides/back flick out and down
                if front > 0.45 and up < 0.85:
                    d = _u(fwd * 0.6 + np.array([0, -1.0, 0]) + np.array([side * 0.7, 0, 0]) + rng.normal(0, 0.12, 3))
                    L = rng.uniform(0.08, 0.13)
                else:
                    d = _u(n0 * 0.45 - fwd * 0.6 + np.array([0, -0.55, 0]) + np.array([side, 0, 0]) * 0.35 + rng.normal(0, 0.18, 3))
                    L = rng.uniform(0.1, 0.17) * (1.0 + 0.25 * max(0, -front))
                w = rng.uniform(0.026, 0.04)
            else:
                # swept-up flame: everything rises and streams back, a few strands fall forward
                if front > 0.6 and up < 0.55 and rng.random_sample() < 0.25:
                    d = _u(fwd * 0.4 + np.array([0, -1.0, 0]) + np.array([side * 0.4, 0, 0]))
                    L = rng.uniform(0.07, 0.11)
                else:
                    d = _u(head_up * 0.75 - fwd * (0.85 + 0.3 * max(front, 0)) + n0 * 0.35 + rng.normal(0, 0.14, 3))
                    L = rng.uniform(0.11, 0.2) * (0.8 + 0.35 * max(up, 0))
                w = rng.uniform(0.028, 0.042)
            # path: hug the scalp first, then lift off along d
            tang = _u(d - n0 * (d @ n0))
            p0 = r0 - n0 * 0.006
            p1 = r0 + n0 * 0.012 + tang * L * 0.3
            p2 = r0 + n0 * 0.02 + tang * L * 0.55 + d * L * 0.25
            p3 = r0 + d * L + n0 * 0.01
            path = bezier(p0, p1, p2, p3, 12)
            t = np.linspace(0, 1, 12)
            widths = w * (1 + 0.35 * np.sin(np.minimum(t * 3, 1) * np.pi / 2)) * (1 - t) ** 0.9 + 0.0008
            hint = np.tile(n0, (12, 1))
            Vt, Ft = tube(path, widths, 0.38, sides=7, up_hint=hint)
            allV.append(Vt); allF.append(Ft + base); base += len(Vt)
        HV, HF = np.concatenate(allV), np.concatenate(allF)
        self.add("hair_locks", HV, HF, self.onehot("head", len(HV)), "hair_" + st, subdiv=1)

    def _clothes(self):
        st = self.style
        V, W, Fb, N = self.V, self.W, self.F_body, self.N
        G, H = self.P.solve()
        torso = self.bw("spine", "root", "breast", "clavicle", "pelvis.")
        legs = self.bw("upperleg", "lowerleg")
        neck = self.bw("neck")
        ua = self.bw("upperarm", "shoulder")
        y = V[:, 1]
        hip_y = H["upperleg01.L"][1]
        # pants from the tights helper
        Ft = B.group_faces("helper-tights")
        Vp, Fp, Wp, used = subset(V, Ft, W, np.ones(len(Ft), bool))
        Np = vnormals(Vp, Fp)
        if st == "kai":       # loose martial-arts pants, flared towards the ankle
            flare = 0.022 + 0.04 * np.clip((0.65 - Vp[:, 1]) / 0.5, 0, 1)
        else:
            flare = 0.014 + 0.016 * np.clip((0.55 - Vp[:, 1]) / 0.4, 0, 1)
        fcp = Vp[Fp].mean(1)[:, 1]
        keep = (fcp > 0.09) & (fcp < hip_y + 0.11)
        Vp2 = Vp + Np * flare[:, None]
        Vp2 = snap(Vp2, Fp[keep], np.array([0, hip_y + 0.11, 0]), [0, 1, 0], 0.04)
        Vp2 = snap(Vp2, Fp[keep], np.array([0, 0.09, 0]), [0, 1, 0], 0.03)
        self.add("pants", Vp2, Fp[keep], Wp, "pants_" + st, subdiv=1)
        # top
        fs_torso = self.face_score(torso + 0.6 * neck * (st == "kai"))
        fs_ua = self.face_score(ua)
        fc = V[Fb].mean(1)
        top_mask = (fs_torso > 0.25) & (fc[:, 1] > hip_y - 0.02)
        if st == "rho":
            # fitted short-sleeve shirt: sleeves to mid upper arm
            sh = {s: H["upperarm01." + s] for s in "LR"}
            el = {s: H["lowerarm01." + s] for s in "LR"}
            sleeve = np.zeros(len(Fb), bool)
            for s in "LR":
                a = (fc - sh[s]) @ _u(el[s] - sh[s]) / np.linalg.norm(el[s] - sh[s])
                sleeve |= (fs_ua > 0.12) & (a < 0.5) & (np.sign(fc[:, 0]) == (1 if s == "L" else -1))
            top_mask |= sleeve
            neck_y = H["neck01"][1] - 0.035
            top_mask &= ~((fc[:, 1] > neck_y) & (np.abs(fc[:, 0]) < 0.11))           # crew neck opening
            Vs, Fs, Ws, used = subset(V, Fb, W, top_mask, 0.006, N)
            Vs = snap(Vs, Fs, np.array([0, neck_y, 0]), [0, 1, 0], 0.03)
            for s_ in "LR":
                ax = _u(el[s_] - sh[s_])
                Vs = snap(Vs, Fs, sh[s_] + ax * 0.48 * np.linalg.norm(el[s_] - sh[s_]), ax, 0.035)
            self.add("top", Vs, Fs, Ws, "top_rho", subdiv=1)
        else:
            # sleeveless high-collar vest, open V in front down to the sternum
            spine_z = H["spine02"][2]
            front_v = (fc[:, 2] > spine_z + 0.07) & (np.abs(fc[:, 0]) < 0.025 + 0.12 * np.clip((fc[:, 1] - (hip_y + 0.33)) / 0.25, 0, 1))
            top_mask &= ~(front_v & (fc[:, 1] > hip_y + 0.3))
            top_mask |= (self.face_score(self.bw("clavicle", "shoulder01", "breast")) > 0.2) & ~front_v
            top_mask |= (self.face_score(neck) > 0.4) & (fc[:, 2] < 0.06)                  # collar back/sides
            off = 0.012 + 0.006 * np.clip((y - (hip_y + 0.35)), 0, 1)
            Vs, Fs, Ws, used = subset(V, Fb, W, top_mask, off * np.ones(len(V)), N)
            self.add("top", Vs, Fs, Ws, "top_kai", subdiv=1)
        # belt / sash
        band = (np.abs(fc[:, 1] - (hip_y + 0.085)) < (0.03 if st == "kai" else 0.022)) & (self.face_score(torso) > 0.3)
        Vb, Fb2, Wb2, used = subset(V, Fb, W, band, 0.019 if st == "kai" else 0.012, N)
        self.add("belt", Vb, Fb2, Wb2, "belt_" + st, subdiv=1)
        # hands: Kai fingerless gloves, Rho long hand wraps up the forearm with bandage ridges
        fingers_far = self.bw("finger2-2", "finger2-3", "finger3-2", "finger3-3", "finger4-2", "finger4-3",
                              "finger5-2", "finger5-3", "finger1-3")
        lower = self.bw("lowerarm02")
        if st == "kai":
            m = (self.face_score(self.bw("wrist", "metacarpal", "finger") + lower * 0.55) > 0.45) & (self.face_score(fingers_far) < 0.3)
            Vg, Fg, Wg, used = subset(V, Fb, W, m, 0.0035, N)
            self.add("gloves", Vg, Fg, Wg, "glove_kai", subdiv=1)
        else:
            arm_s = self.bw("wrist", "metacarpal", "finger1-1", "finger2-1", "finger3-1", "finger4-1", "finger5-1") + lower + 0.6 * self.bw("lowerarm01")
            m = (self.face_score(arm_s) > 0.45) & (self.face_score(fingers_far) < 0.3)
            # ridge offset: bands along the forearm axis
            off = np.zeros(len(V))
            for s in "LR":
                a0, a1 = H["lowerarm01." + s], H["wrist." + s]
                ax = _u(a1 - a0)
                tt = (V - a0) @ ax
                ridge = 0.5 + 0.5 * np.cos(tt * 2 * np.pi / 0.022)
                sel = np.sign(V[:, 0]) == (1 if s == "L" else -1)
                off[sel] = 0.004 + 0.0018 * ridge[sel]
            Vg, Fg, Wg, used = subset(V, Fb, W, m, off, N)
            self.add("wraps", Vg, Fg, Wg, "wrap_rho", subdiv=1)
        # shoes
        m = self.face_score(self.bw("foot", "toe", "lowerleg02")) > 0.4
        m &= V[Fb].mean(1)[:, 1] < 0.14
        off = 0.014 + 0.012 * (V[:, 1] < 0.035)
        Vf, Ff, Wf, used = subset(V, Fb, W, m, off, N)
        Vf = snap(Vf, Ff, np.array([0, 0.14, 0]), [0, 1, 0], 0.04)
        self.add("shoes", Vf, Ff, Wf, "shoe_" + st, subdiv=1)

    # ---------- posing ----------
    def posed(self):
        """skin every piece with the current Poser state."""
        out = []
        for p in self.pieces:
            Vp = self.P.skin(p.V, p.W) if p.W is not self.W else self.P.skin()
            out.append((p, Vp))
        return out
