"""materials, lights and helpers to turn posed fighters into a render spec."""
import numpy as np

import scene as S

MATS = {
    # shared
    "skin": {"color": [0.72, 0.52, 0.42], "rough": 0.45, "sss": 0.15, "id": [1.0, 0.8, 0.6]},
    "sclera": {"color": [0.95, 0.95, 0.97], "rough": 0.2, "coat": 0.6, "id": [1.0, 1.0, 1.0]},
    "pupil": {"color": [0.01, 0.01, 0.015], "rough": 0.1, "coat": 1.0, "id": [0.0, 0.0, 0.0]},
    "brow": {"color": [0.03, 0.03, 0.05], "rough": 0.6, "id": [0.1, 0.1, 0.1]},
    # KAI — cyan / blue
    "iris_kai": {"color": [0.05, 0.55, 0.85], "rough": 0.15, "coat": 1.0, "emit": 0.6, "emit_color": [0.2, 0.8, 1.0], "id": [0.0, 0.6, 1.0]},
    "hair_kai": {"color": [0.02, 0.035, 0.09], "rough": 0.4, "sheen": 0.0, "coat": 0.25, "id": [0.0, 0.2, 0.6]},
    "top_kai": {"color": [0.03, 0.1, 0.32], "rough": 0.6, "sheen": 0.4, "id": [0.1, 0.4, 0.9]},
    "pants_kai": {"color": [0.78, 0.84, 0.9], "rough": 0.8, "sheen": 0.2, "id": [0.0, 0.3, 0.7]},
    "belt_kai": {"color": [0.0, 0.45, 0.75], "rough": 0.6, "id": [0.0, 0.7, 0.9]},
    "glove_kai": {"color": [0.03, 0.04, 0.07], "rough": 0.4, "coat": 0.4, "id": [0.1, 0.2, 0.4]},
    "shoe_kai": {"color": [0.05, 0.07, 0.12], "rough": 0.5, "id": [0.1, 0.2, 0.3]},
    # RHO — red / orange
    "iris_rho": {"color": [0.85, 0.3, 0.05], "rough": 0.15, "coat": 1.0, "emit": 0.6, "emit_color": [1.0, 0.5, 0.1], "id": [1.0, 0.4, 0.0]},
    "hair_rho": {"color": [0.9, 0.88, 0.85], "rough": 0.35, "sheen": 0.5, "coat": 0.3, "id": [1.0, 0.95, 0.85]},
    "top_rho": {"color": [0.06, 0.03, 0.03], "rough": 0.55, "sheen": 0.3, "id": [0.35, 0.05, 0.0]},
    "pants_rho": {"color": [0.85, 0.83, 0.8], "rough": 0.75, "sheen": 0.2, "id": [0.9, 0.6, 0.4]},
    "belt_rho": {"color": [0.08, 0.05, 0.04], "rough": 0.4, "coat": 0.5, "id": [0.3, 0.1, 0.0]},
    "wrap_rho": {"color": [0.92, 0.9, 0.86], "rough": 0.85, "id": [1.0, 0.85, 0.7]},
    "shoe_rho": {"color": [0.15, 0.05, 0.03], "rough": 0.5, "id": [0.5, 0.15, 0.05]},
}


for _b in ("skin", "sclera", "pupil", "brow"):
    for _f in ("kai", "rho"):
        MATS[_b + "_" + _f] = dict(MATS[_b])
# unique flat ID colour per material (used by the ASCII stage to know fighter + material class)
for _i, _k in enumerate(sorted(MATS)):
    MATS[_k]["id"] = [((_i * 47 + 20) % 256) / 255, ((_i * 89 + 60) % 256) / 255, ((_i * 151 + 100) % 256) / 255]


def fighter_of(mat):
    return "kai" if mat.endswith("_kai") else "rho" if mat.endswith("_rho") else None


def class_of(mat):
    return mat.split("_")[0]


def fight_lights(key=1.0, rim=1.0):
    """black stage, strong coloured rims: cyan from KAI's side (−X), orange from RHO's side (+X)."""
    return [
        {"type": "AREA", "loc": [0.3, 3.4, 3.2], "target": [0, 1.3, 0], "energy": 380 * key, "size": 2.5, "color": [1, 0.97, 0.94]},
        {"type": "AREA", "loc": [-3.2, 2.4, -1.6], "target": [-0.4, 1.4, 0], "energy": 1100 * rim, "size": 1.2, "color": [0.25, 0.8, 1.0]},
        {"type": "AREA", "loc": [3.2, 2.4, -1.6], "target": [0.4, 1.4, 0], "energy": 1100 * rim, "size": 1.2, "color": [1.0, 0.45, 0.12]},
        {"type": "AREA", "loc": [0, 0.4, 3.0], "target": [0, 1.2, 0], "energy": 90 * key, "size": 3.0, "color": [0.8, 0.85, 1.0]},
    ]


def meshes_for(name, posed):
    out = []
    for p, Vp in posed:
        kw = {}
        if p.matidx is not None:
            path = S.save_mesh("%s_%s" % (name, p.name), Vp, p.F, p.matidx, p.matnames)
        else:
            path = S.save_mesh("%s_%s" % (name, p.name), Vp, p.F)
        out.append({"npz": path, "material": p.mat, "subdiv": p.subdiv, "smooth": p.smooth})
    return out
