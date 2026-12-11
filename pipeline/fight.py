"""fist-clash pose for both fighters, placed so their punching fists meet at the world origin."""
import numpy as np

import character as C
import mhkit as M
import pose as PS

CONTACT_Y = 1.27


def _u(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def fist_center(f, s):
    k = [i for i, b in enumerate(f.P.order) if b.endswith("." + s) and (b.startswith("finger") or b.startswith("metacarpal"))]
    w = f.W[:, k].sum(1)
    Vs = f.P.skin()
    return Vs[w > 0.6].mean(0)


def clash_pose(f):
    P = f.P
    kai = f.style == "kai"
    # stance & torso (pose space: +Z forward, +X = character's left)
    PS.torso(P, lean=0.55 if kai else 0.6, twist=0.62 if kai else 0.45, drop=0.16 if kai else 0.18,
             hip_twist=0.42 if kai else 0.3, side_bend=-0.08)
    PS.leg(P, "L", [0.2, 0.09, 0.52 if kai else 0.46], [0.15, 0, 1])
    PS.leg(P, "R", [-0.26, 0.13, -0.5 if kai else -0.44], [0, 0, 1])
    G, H = P.solve()
    sh = H["upperarm01.R"]
    reach = PS.chain_len(P, ["upperarm01.R", "upperarm02.R"]) + PS.chain_len(P, ["lowerarm01.R", "lowerarm02.R"])
    if kai:     # straight cross: almost full extension, slightly inward, at contact height
        d = _u([0.16, (CONTACT_Y - sh[1]) / reach, 1.0])
        PS.arm(P, "R", sh + d * reach * 0.985, [-0.4, -1, -0.2])
    else:       # bent-elbow cross, elbow out and down
        d = _u([0.3, (CONTACT_Y - sh[1]) / reach + 0.02, 1.0])
        PS.arm(P, "R", sh + d * reach * 0.86, [-1, -0.7, -0.1])
    PS.wrist_straight(P, "R")
    G, H = P.solve()
    if kai:     # other fist chambered at the hip
        PS.arm(P, "L", H["upperleg01.L"] + np.array([0.06, 0.13, 0.12]), [0.3, -0.2, -1])
    else:       # guard by the chin
        PS.arm(P, "L", H["head"] + np.array([0.06, -0.1, 0.17]), [0.5, -1, 0])
    PS.wrist_straight(P, "L")
    PS.fist(P, "R"); PS.fist(P, "L")
    G, H = P.solve()
    PS.head_look(P, H["head"] + np.array([0.05, -0.02, 1.0]), 1.0)
    G, H = P.solve()
    P.rotate("neck01", [1, 0, 0], 0.12)                 # chin tucked, eyes up at the opponent


def world(f, side):
    """pose space -> world: KAI (side=+1) faces +X, RHO (side=-1) faces -X; punching fist front at x=0, z=0."""
    th = side * np.pi / 2
    R = M.axis_angle([0, 1, 0], th)
    posed = f.posed()
    fc = fist_center(f, "R") @ R.T
    G, H = f.P.solve()
    fdir = _u((f.P.tail("metacarpal3.R", G, H) - H["wrist.R"]) @ R.T)
    front = fc + fdir * 0.05
    t = np.array([-front[0], 0, -front[2]])
    return [(p, V @ R.T + t) for p, V in posed], fc + t


def build_clash():
    kai, rho = C.Fighter("kai"), C.Fighter("rho")
    clash_pose(kai); clash_pose(rho)
    pk, ck = world(kai, 1)
    pr, cr = world(rho, -1)
    return kai, rho, pk, pr, (ck, cr)
