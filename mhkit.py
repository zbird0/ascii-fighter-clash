"""MakeHuman (CC0) base mesh loader: morph targets, skeleton joints, skin weights, linear-blend posing.

Data: makehumancommunity/makehuman  makehuman/data  (base.obj, targets, rigs) — released CC0.
Units: MakeHuman decimetres -> we convert to metres (x0.1). +Y up, character faces +Z.
"""
import json
import os

import numpy as np

from config import MAKEHUMAN as MH


def load_obj(path=os.path.join(MH, "3dobjs", "base.obj")):
    V, faces, groups = [], [], []
    g = None
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            g = line.split()[1]
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            faces.append(idx)
            groups.append(g)
    return np.array(V, np.float64), faces, groups


def load_target(name):
    path = name if os.path.isabs(name) else os.path.join(MH, "targets", name)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = np.loadtxt(path, comments="#", ndmin=2)
    if d.size == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    return d[:, 0].astype(np.int64), d[:, 1:4]


def apply_targets(V, spec):
    """spec: list of (target path relative to targets/, weight)."""
    V = V.copy()
    for name, w in spec:
        if w == 0:
            continue
        i, d = load_target(name)
        V[i] += d * w
    return V


def load_skeleton():
    s = json.load(open(os.path.join(MH, "rigs", "default.mhskel")))
    w = json.load(open(os.path.join(MH, "rigs", "default_weights.mhw")))["weights"]
    return s, w


def joint_positions(V, skel):
    out = {}
    for name, verts in skel["joints"].items():
        out[name] = V[np.asarray(verts)].mean(0)
    return out


def bone_rest(V, skel):
    """bone -> (head, tail, parent)."""
    J = joint_positions(V, skel)
    out = {}
    for b, d in skel["bones"].items():
        out[b] = (J[d["head"]], J[d["tail"]], d["parent"])
    return out


def bone_order(skel):
    order, seen = [], set()

    def visit(b):
        if b in seen:
            return
        p = skel["bones"][b]["parent"]
        if p:
            visit(p)
        seen.add(b)
        order.append(b)
    for b in skel["bones"]:
        visit(b)
    return order


def weight_matrix(weights, bones, nverts):
    """dense (nverts, nbones) normalised weights."""
    idx = {b: k for k, b in enumerate(bones)}
    Wm = np.zeros((nverts, len(bones)))
    for b, lst in weights.items():
        if b not in idx:
            continue
        a = np.asarray(lst)
        Wm[a[:, 0].astype(int), idx[b]] += a[:, 1]
    s = Wm.sum(1, keepdims=True)
    Wm = np.where(s > 0, Wm / np.maximum(s, 1e-9), 0)
    return Wm


def rot_between(a, b):
    """minimal rotation matrix turning direction a onto b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if c < -0.999999:
        axis = np.cross(a, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return axis_angle(axis, np.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def axis_angle(axis, ang):
    axis = np.asarray(axis, np.float64); axis = axis / np.linalg.norm(axis)
    x, y, z = axis; c, s = np.cos(ang), np.sin(ang); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class Poser:
    """Forward kinematics on the MakeHuman skeleton. Each bone gets a *global* rotation built as:
    R_bone = R_parent_global @ R_local, where R_local is set by aim()/twist()/rotate()."""

    def __init__(self, V, skel, weights):
        self.V = V
        self.skel = skel
        self.order = bone_order(skel)
        self.rest = bone_rest(V, skel)
        self.W = weight_matrix(weights, self.order, len(V))
        self.local = {b: np.eye(3) for b in self.order}
        self.root_R = np.eye(3)
        self.root_T = np.zeros(3)

    def solve(self):
        """global rotation + head position per bone after posing."""
        G, H = {}, {}
        for b in self.order:
            h0, t0, p = self.rest[b]
            if p:
                Rp = G[p]
                ph0 = self.rest[p][0]
                head = H[p] + Rp @ (h0 - ph0)
                G[b] = Rp @ self.local[b]
            else:
                head = self.root_R @ h0 + self.root_T
                G[b] = self.root_R @ self.local[b]
            H[b] = head
        return G, H

    def tail(self, b, G=None, H=None):
        if G is None:
            G, H = self.solve()
        h0, t0, _ = self.rest[b]
        return H[b] + G[b] @ (t0 - h0)

    def aim(self, b, direction, strength=1.0):
        """rotate bone b (in addition to its parent) so its head->tail points along world `direction`."""
        G, H = self.solve()
        h0, t0, p = self.rest[b]
        cur = G[b] @ (t0 - h0)
        R = rot_between(cur, np.asarray(direction, np.float64))
        if strength != 1.0:
            ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) * strength
            R = axis_angle(ax, ang) if np.linalg.norm(ax) > 1e-9 else np.eye(3)
        Gp = G[p] if p else self.root_R
        # new global = R @ G[b]  ->  new local = Gp^-1 @ R @ G[b]
        self.local[b] = Gp.T @ R @ G[b]

    def rotate(self, b, axis_world, ang):
        G, H = self.solve()
        p = self.rest[b][2]
        Gp = G[p] if p else self.root_R
        self.local[b] = Gp.T @ axis_angle(axis_world, ang) @ G[b]

    def twist(self, b, ang):
        G, H = self.solve()
        h0, t0, _ = self.rest[b]
        self.rotate(b, G[b] @ (t0 - h0), ang)

    def skin(self, V=None, extra=None):
        """linear blend skinning of vertices V (default: rest body). extra: (verts, weightmatrix) for attached meshes."""
        G, H = self.solve()
        V = self.V if V is None else V
        Wm = self.W if extra is None else extra
        out = np.zeros_like(V)
        for k, b in enumerate(self.order):
            w = Wm[:, k]
            nz = w > 0
            if not nz.any():
                continue
            h0 = self.rest[b][0]
            out[nz] += w[nz, None] * ((V[nz] - h0) @ G[b].T + H[b])
        return out
