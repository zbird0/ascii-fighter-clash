"""Body shapes for the two fighters, from the MakeHuman CC0 base mesh + its morph targets."""
import numpy as np

import mhkit as M

MD = "macrodetails/"


def macro(muscle_max, weight_min, height_max, prop=1.0, asian=0.5):
    """young male, mixes of muscle/weight/height. Weights for each macro family sum to 1."""
    spec = []
    mus = {"maxmuscle": muscle_max, "averagemuscle": 1 - muscle_max}
    wgt = {"minweight": weight_min, "averageweight": 1 - weight_min}
    for mk, mw in mus.items():
        for wk, ww in wgt.items():
            w = mw * ww
            spec.append((MD + "universal-male-young-%s-%s.target" % (mk, wk), w))
            spec.append((MD + "height/male-young-%s-%s-maxheight.target" % (mk, wk), w * height_max))
            spec.append((MD + "proportions/male-young-%s-%s-idealproportions.target" % (mk, wk), w * prop))
    spec.append((MD + "asian-male-young.target", asian))
    spec.append((MD + "caucasian-male-young.target", 1 - asian))
    return spec


def local(pairs):
    out = []
    for name, w in pairs:
        if w > 0:
            out.append((name + "-incr.target", w))
        elif w < 0:
            out.append((name + "-decr.target", -w))
    return out


# KAI: lean, long-limbed striker (anime "speed" build)
KAI = macro(0.75, 0.8, 0.15, asian=0.65) + local([
    ("torso/torso-muscle-pectoral", 0.5), ("torso/torso-muscle-dorsi", 0.6),
    ("armslegs/r-upperarm-muscle", 0.45), ("armslegs/l-upperarm-muscle", 0.45),
    ("armslegs/r-lowerarm-muscle", 0.4), ("armslegs/l-lowerarm-muscle", 0.4),
    ("armslegs/r-upperarm-shoulder-muscle", 0.5), ("armslegs/l-upperarm-shoulder-muscle", 0.5),
    ("head/head-scale-vert", 0.15), ("head/head-invertedtriangular", 0.0),
])
# RHO: broader, heavier brawler
RHO = macro(1.0, 0.55, 0.05, asian=0.45) + local([
    ("torso/torso-muscle-pectoral", 0.9), ("torso/torso-muscle-dorsi", 0.9),
    ("armslegs/r-upperarm-muscle", 0.9), ("armslegs/l-upperarm-muscle", 0.9),
    ("armslegs/r-lowerarm-muscle", 0.8), ("armslegs/l-lowerarm-muscle", 0.8),
    ("armslegs/r-upperarm-shoulder-muscle", 0.9), ("armslegs/l-upperarm-shoulder-muscle", 0.9),
    ("armslegs/r-upperleg-muscle", 0.5), ("armslegs/l-upperleg-muscle", 0.5),
    ("torso/torso-scale-horiz", 0.25), ("head/head-square", 0.0),
])

_base = None


def base():
    global _base
    if _base is None:
        _base = M.load_obj()
    return _base


def build(spec):
    """-> verts in metres (all 19158, incl. helpers), body quad faces, groups, faces list."""
    V0, F, G = base()
    keep = []
    for s, w in spec:
        try:
            M.load_target(s)
            keep.append((s, w))
        except OSError:
            print("missing target", s)
    V = M.apply_targets(V0, keep)
    V = V * 0.1
    V[:, 1] -= V[np.array([i for f, g in zip(F, G) if g == "body" for i in f])][:, 1].min()   # feet on y=0
    return V


def body_faces():
    V0, F, G = base()
    return np.array([f for f, g in zip(F, G) if g == "body"])


def group_faces(name):
    V0, F, G = base()
    return np.array([f for f, g in zip(F, G) if g == name])


def group_verts(name):
    return np.unique(group_faces(name).reshape(-1))
