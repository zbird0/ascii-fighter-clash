"""helpers: save meshes, write render spec, call Blender."""
import json
import os
import subprocess

import numpy as np

from config import OUT, blender_cmd
RENDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_bpy.py")
os.makedirs(OUT, exist_ok=True)


def save_mesh(name, V, F, matidx=None, matnames=None):
    path = os.path.join(OUT, name + ".npz")
    F = np.asarray(F)
    kw = {"V": np.asarray(V, np.float64), "F": F}
    if matidx is not None:
        kw["matidx"] = np.asarray(matidx, np.int32)
        kw["matnames"] = np.asarray(matnames)
    np.savez(path, **kw)
    return path


def render(spec, name, timeout=1800):
    spec = dict(spec)
    spec["out"] = os.path.join(OUT, name)
    sp = os.path.join(OUT, name + ".json")
    json.dump(spec, open(sp, "w"), indent=1)
    r = subprocess.run(blender_cmd(RENDER, sp), capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or "Error" in r.stderr[-2000:]:
        print(r.stdout[-1500:], r.stderr[-3000:])
    return spec["out"]


def orbit_cam(target, dist, yaw_deg, height, lens=50):
    a = np.radians(yaw_deg)
    t = np.asarray(target, float)
    loc = [t[0] + dist * np.sin(a), height, t[2] + dist * np.cos(a)]
    return {"loc": loc, "target": list(t), "lens": lens}
