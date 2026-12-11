"""10-second fight: two exchange chains, orbiting/zooming camera, per-frame posed meshes + events.

Chain 1 (0-5 s):  KAI straight -> RHO blocks | KAI hook -> RHO slips | counter crosses CLASH (2.3 s) | reset
Chain 2 (5-10 s): roles swapped, CLASH at 7.3 s, back to guard at 10 s -> seamless loop.
"""
import json
import os

import numpy as np

import character as C
import fight as FT
import mhkit as M
import pose as PS

FPS, DUR = 24, 10.0
NF = int(FPS * DUR)
from config import ANIM as OUT
os.makedirs(OUT + "mesh", exist_ok=True)
CONTACT = np.array([0.0, 1.285, 0.0])
T_CLASH = (2.3, 7.3)


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------- named states ----------
def state(name, kai):
    base = dict(lean=0.3, twist=0.15, drop=0.12, hip=0.1, side=0.0, step=0.0, R="guard", L="guard")
    if name == "guard":
        return base
    if name == "punch":
        return dict(base, lean=0.5, twist=0.58, drop=0.15, hip=0.38, step=0.05, R="head", L="chamber" if kai else "guard")
    if name == "hook":
        return dict(base, lean=0.45, twist=-0.4, drop=0.15, hip=-0.25, step=0.03, L="hook")
    if name == "block":
        return dict(base, lean=0.38, twist=0.05, drop=0.17, L="block", R="guard")
    if name == "dodge":
        return dict(base, lean=-0.12, twist=-0.15, drop=0.24, side=0.38 if kai else -0.38)
    if name == "clash":   # exactly the reviewed clash pose
        return dict(lean=0.55 if kai else 0.6, twist=0.62 if kai else 0.45, drop=0.16 if kai else 0.18,
                    hip=0.42 if kai else 0.3, side=-0.08, step=0.0, R="contact", L="chamber" if kai else "guard")
    raise KeyError(name)


def build_schedule():
    """non-stop exchange: a beat every 0.28 s, attacker switches often, defender blocks a straight / slips a hook."""
    rng = np.random.RandomState(4)
    A, B, ev = [(0.0, "guard")], [(0.0, "guard")], []
    t, last = 0.3, "kai"
    clash_win = [(tc - 0.28, tc + 0.42) for tc in T_CLASH]
    while t < 9.72:
        hit = next((w for w in clash_win if w[0] <= t < w[1]), None)
        if hit:
            tc = hit[0] + 0.28
            for K in (A, B):
                K += [(tc, "clash"), (tc + 0.2, "clash")]
            ev.append((tc, "clash", None, "R"))
            t = hit[1]
            continue
        att = last if rng.random_sample() < 0.45 else ("rho" if last == "kai" else "kai")
        move = "punch" if rng.random_sample() < 0.55 else "hook"
        dfn = "block" if move == "punch" else "dodge"
        (A if att == "kai" else B).append((t, move))
        (B if att == "kai" else A).append((t, dfn))
        if move == "punch":
            ev.append((t, "block_hit", "rho" if att == "kai" else "kai", "R"))
        last = att
        t += 0.28 + rng.uniform(-0.03, 0.03)
    A.append((DUR, "guard")); B.append((DUR, "guard"))
    return A, B, ev


A_KEYS, B_KEYS, EVENTS = build_schedule()


def blend_at(keys, t, kai):
    for (t0, a), (t1, b) in zip(keys[:-1], keys[1:]):
        if t0 <= t <= t1:
            return state(a, kai), state(b, kai), ss((t - t0) / max(t1 - t0, 1e-6))
    return state(keys[-1][1], kai), state(keys[-1][1], kai), 0.0


class Rig:
    def __init__(self, style, side, Rw, tw):
        self.f = C.Fighter(style)
        self.kai = style == "kai"
        self.side, self.Rw, self.tw = side, Rw, tw
        self.rest_local = {b: np.eye(3) for b in self.f.P.order}

    def to_pose(self, w):
        return (np.asarray(w) - self.tw) @ self.Rw

    def to_world(self, p):
        return np.asarray(p) @ self.Rw.T + self.tw

    def targets(self, kind, P, opp_head_w):
        G, H = P.solve()
        head, hipL = H["head"], H["upperleg01.L"]
        if kind == "guard_R":
            return head + np.array([-0.09, -0.13, 0.17]), np.array([-0.5, -1, 0])
        if kind == "guard_L":
            return head + np.array([0.07, -0.1, 0.22]), np.array([0.5, -1, 0])
        if kind == "chamber_L":
            return hipL + np.array([0.06, 0.13, 0.12]), np.array([0.3, -0.2, -1])
        if kind == "block_L":
            return head + np.array([0.0, 0.03, 0.2]), np.array([1, -0.6, 0.2])
        if kind == "head_R":
            return self.to_pose(opp_head_w) + np.array([0, -0.03, -0.05]), np.array([-0.4, -1, -0.2])
        if kind == "hook_L":
            return self.to_pose(opp_head_w) + np.array([0.12, 0.0, -0.08]), np.array([1, 0.15, -0.4])
        if kind == "contact_R":
            return self.to_pose(CONTACT + np.array([-self.side * 0.05, 0, 0])), (np.array([-0.4, -1, -0.2]) if self.kai else np.array([-1, -0.7, -0.1]))
        raise KeyError(kind)

    def pose(self, t, keys, opp_head_w):
        P = self.f.P
        P.local = {b: np.eye(3) for b in P.order}
        a, b, w = blend_at(keys, t, self.kai)
        mix = lambda k: a[k] * (1 - w) + b[k] * w
        PS.torso(P, lean=mix("lean"), twist=mix("twist"), drop=mix("drop"), hip_twist=mix("hip"), side_bend=mix("side") - 0.08)
        P.root_T = P.root_T + np.array([0, 0, mix("step")])
        PS.leg(P, "L", [0.2, 0.09, 0.52 if self.kai else 0.46], [0.15, 0, 1])
        PS.leg(P, "R", [-0.26, 0.13, -0.5 if self.kai else -0.44], [0, 0, 1])
        for s_ in ("R", "L"):
            ta, pa = self.targets(a[s_] + "_" + s_, P, opp_head_w)
            tb, pb = self.targets(b[s_] + "_" + s_, P, opp_head_w)
            PS.arm(P, s_, ta * (1 - w) + tb * w, pa * (1 - w) + pb * w)
            PS.wrist_straight(P, s_)
        PS.fist(P, "R"); PS.fist(P, "L")
        G, H = P.solve()
        PS.head_look(P, self.to_pose(opp_head_w), 0.85)
        posed = self.f.posed()
        G, H = P.solve()
        fists = {s_: self.to_world(FT.fist_center(self.f, s_)) for s_ in ("R", "L")}
        head_w = self.to_world(H["head"])
        return [(p, self.to_world(V)) for p, V in posed], fists, head_w


def camera(t):
    # one full orbit per loop; at each clash the camera sits on a front-3/4 diagonal (45 deg, then -45 deg)
    u = ((t - T_CLASH[0]) / DUR) % 1.0
    yaw = np.radians(45 + 360 * u + 90 * np.sin(np.pi * u))
    z = max(max(np.exp(-((t - tc) / 0.45) ** 2), np.exp(-((t - tc - DUR) / 0.45) ** 2), np.exp(-((t - tc + DUR) / 0.45) ** 2)) for tc in T_CLASH)
    dist = 2.95 - 1.2 * z
    h = 1.3 + 0.0 * z
    ty = 0.92 + 0.2 * z
    lens = 21 - 1 * z
    shake = sum(np.exp(-(t - tc) / 0.08) * (t > tc) for tc in T_CLASH) * 0.025
    loc = [dist * np.sin(yaw) + shake * np.sin(t * 90), h + shake * np.cos(t * 70), dist * np.cos(yaw)]
    return {"loc": [float(v) for v in loc], "target": [0.0, float(ty), 0.0], "lens": float(lens)}


def main():
    # world placement from the reviewed clash pose (constant through the fight)
    kai0, rho0, pk, pr, _ = FT.build_clash()
    rigs = {}
    for style, f0, side in (("kai", kai0, 1), ("rho", rho0, -1)):
        Rw = M.axis_angle([0, 1, 0], side * np.pi / 2)
        _, cw = FT.world(f0, side)                         # fist centre after placement
        fc_pose = FT.fist_center(f0, "R")
        G, H = f0.P.solve()
        fdir = (f0.P.tail("metacarpal3.R", G, H) - H["wrist.R"]); fdir /= np.linalg.norm(fdir)
        front = (fc_pose + fdir * 0.05) @ Rw.T
        tw = np.array([-front[0], 0, -front[2]])
        rigs[style] = Rig(style, side, Rw, tw)
    head = {"kai": np.array([-0.55, 1.6, 0.0]), "rho": np.array([0.55, 1.6, 0.0])}
    meta = {"fps": FPS, "frames": NF, "cams": [], "fists": [], "events": EVENTS, "pieces": {}}
    for i in range(NF):
        t = i / FPS
        out = {}
        fists = {}
        for style, keys, opp in (("kai", A_KEYS, "rho"), ("rho", B_KEYS, "kai")):
            posed, fs, hw = rigs[style].pose(t, keys, head[opp])
            head[style] = hw
            fists[style] = {k: v.tolist() for k, v in fs.items()}
            for p, V in posed:
                out["%s_%s" % (style, p.name)] = V.astype(np.float32)
                if i == 0:
                    meta["pieces"]["%s_%s" % (style, p.name)] = {"F": OUT + "mesh/F_%s_%s.npy" % (style, p.name), "material": p.mat,
                                                                 "subdiv": p.subdiv, "matidx": p.matidx is not None}
                    np.save(OUT + "mesh/F_%s_%s.npy" % (style, p.name), np.asarray(p.F))
                    if p.matidx is not None:
                        np.save(OUT + "mesh/M_%s_%s.npy" % (style, p.name), np.asarray(p.matidx))
                        meta["pieces"]["%s_%s" % (style, p.name)]["matnames"] = list(p.matnames)
        np.savez(OUT + "mesh/f%03d.npz" % i, **out)
        meta["cams"].append(camera(t))
        meta["fists"].append(fists)
        if i % 24 == 0:
            print("frame", i, flush=True)
    json.dump(meta, open(OUT + "meta.json", "w"))


if __name__ == "__main__":
    main()
