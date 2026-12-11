"""Posing on the MakeHuman skeleton: two-bone IK for arms/legs, real fists (curled finger bones), torso twist."""
import numpy as np

import mhkit as M


def _u(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def two_bone(root, target, l1, l2, pole):
    """elbow/knee position for a 2-bone chain; pole = direction the joint should bend towards."""
    root, target = np.asarray(root), np.asarray(target)
    d = target - root
    dist = np.clip(np.linalg.norm(d), abs(l1 - l2) + 1e-4, (l1 + l2) * 0.999)
    dn = d / np.linalg.norm(d)
    a = (l1 * l1 + dist * dist - l2 * l2) / (2 * dist)
    h = np.sqrt(max(l1 * l1 - a * a, 0))
    pole = _u(np.asarray(pole) - dn * (np.asarray(pole) @ dn))
    return root + dn * a + pole * h, root + dn * dist


def chain_len(P, bones):
    return sum(np.linalg.norm(P.rest[b][1] - P.rest[b][0]) for b in bones)


def arm(P, s, wrist_target, pole):
    """s = 'L' or 'R'. Places the wrist (lowerarm02 tail) at wrist_target, elbow bending towards pole."""
    G, H = P.solve()
    up = ["upperarm01." + s, "upperarm02." + s]
    lo = ["lowerarm01." + s, "lowerarm02." + s]
    sh = H[up[0]]
    elbow, wrist = two_bone(sh, wrist_target, chain_len(P, up), chain_len(P, lo), pole)
    for b in up:
        G, H = P.solve(); P.aim(b, elbow - H[b])
    for b in lo:
        G, H = P.solve(); P.aim(b, wrist - H[b])
    return elbow, wrist


def leg(P, s, ankle_target, pole):
    G, H = P.solve()
    up = ["upperleg01." + s, "upperleg02." + s]
    lo = ["lowerleg01." + s, "lowerleg02." + s]
    hip = H[up[0]]
    knee, ankle = two_bone(hip, ankle_target, chain_len(P, up), chain_len(P, lo), pole)
    for b in up:
        G, H = P.solve(); P.aim(b, knee - H[b])
    for b in lo:
        G, H = P.solve(); P.aim(b, ankle - H[b])


def hand_frame(P, s):
    G, H = P.solve()
    f = _u(P.tail("metacarpal2." + s, G, H) - H["wrist." + s])
    across = _u(H["finger5-1." + s] - H["finger2-1." + s])
    n = _u(np.cross(f, across))
    thumb = P.tail("finger1-3." + s, G, H)
    palm_c = (H["finger2-1." + s] + H["finger5-1." + s]) / 2
    if (thumb - palm_c) @ n < 0:
        n = -n                                    # n points to the palm side
    return f, across, n, palm_c


def fist(P, s, curl=(1.45, 1.65, 1.2), thumb_out=0.012):
    """close the hand: curl fingers 2..5 towards the palm, fold the thumb over them."""
    f, across, n, palm_c = hand_frame(P, s)
    for k in range(2, 6):
        G, H = P.solve()
        b0 = "finger%d-1.%s" % (k, s)
        hinge = _u(np.cross(_u(P.tail(b0, G, H) - H[b0]), n))   # fixed knuckle hinge axis
        for j, ang in zip((1, 2, 3), curl):
            P.rotate("finger%d-%d.%s" % (k, j, s), hinge, ang)
    # thumb: swing towards the palm, then fold its tip over the index/middle fingers
    # thumb folds across the front of the curled index/middle fingers
    G, H = P.solve()
    mid = (H["finger2-2." + s] + H["finger3-2." + s]) / 2
    out = _u(mid - palm_c)
    tgt = mid + out * thumb_out
    P.aim("finger1-1." + s, (H["finger1-1." + s] * 0.0 + tgt) - H["finger1-1." + s], strength=0.45)
    for b in ("finger1-2." + s, "finger1-3." + s):
        G, H = P.solve()
        P.aim(b, tgt - H[b])


def wrist_straight(P, s, roll=0.0):
    G, H = P.solve()
    P.aim("wrist." + s, G["lowerarm02." + s] @ (P.rest["lowerarm02." + s][1] - P.rest["lowerarm02." + s][0]))
    if roll:
        P.twist("wrist." + s, roll)


def torso(P, lean=0.0, twist=0.0, side_bend=0.0, drop=0.0, hip_twist=0.0):
    """lean>0 bends forward (towards +Z), twist>0 turns the chest to the character's left (+X → +Z)."""
    P.root_T = np.array([0, -drop, 0.0])
    P.root_R = M.axis_angle([0, 1, 0], hip_twist)
    spine = ["spine05", "spine04", "spine03", "spine02", "spine01"]
    for b in spine:
        P.rotate(b, [1, 0, 0], lean / len(spine))
        P.rotate(b, [0, 1, 0], twist / len(spine))
        P.rotate(b, [0, 0, 1], side_bend / len(spine))


def head_look(P, target, amount=1.0):
    G, H = P.solve()
    for b, w in (("neck01", 0.3), ("neck02", 0.3), ("head", 0.4)):
        G, H = P.solve()
        cur = G[b] @ np.array([0, 0, 1.0])
        P_ = H[b]
        want = _u(np.asarray(target) - P_)
        R = M.rot_between(cur, want)
        ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) * w * amount
        if np.linalg.norm(ax) > 1e-9:
            P.rotate(b, ax, ang)
