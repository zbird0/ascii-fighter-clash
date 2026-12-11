"""Run the whole pipeline: pose -> Blender data passes -> code render -> reel.

    python pipeline/run_all.py                 # everything
    python pipeline/run_all.py --from passes   # resume at a stage
    FIGHT_DEVICE=OPTIX python pipeline/run_all.py   # render the passes on an RTX GPU
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config  # noqa: E402

STAGES = ["pose", "passes", "code", "reel"]


def run(cmd):
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def make_side_clips():
    """spawn (2.5 s before the fight) and dissolve (1.5 s after) reuse the guard pose of frame 0."""
    import shutil
    import anim as A
    meta = json.load(open(A.OUT + "meta.json"))
    for tag, n, t0 in (("s", 60, -2.5), ("d", 36, 10.0)):
        d = os.path.join(config.OUT, "anim_" + tag) + os.sep
        os.makedirs(d + "mesh", exist_ok=True)
        for i in range(n):
            p = d + "mesh/f%03d.npz" % i
            if not os.path.exists(p):
                shutil.copyfile(A.OUT + "mesh/f000.npz", p)
        m = dict(meta); m["frames"] = n; m["cams"] = [A.camera(t0 + i / A.FPS) for i in range(n)]
        json.dump(m, open(d + "meta.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES, default="pose")
    ap.add_argument("--res", default="540x960", help="data pass resolution (upscaled to 1080x1920 for the glyphs)")
    a = ap.parse_args()
    todo = STAGES[STAGES.index(a.start):]
    py = sys.executable
    w, h = a.res.split("x")
    if "pose" in todo:
        run([py, os.path.join(HERE, "anim.py")])
        make_side_clips()
    if "passes" in todo:
        rb = os.path.join(HERE, "render_frames_bpy.py")
        for tag, n in (("anim", 240), ("anim_s", 60), ("anim_d", 36)):
            base = os.path.join(config.OUT, tag)
            run(config.blender_cmd(rb, os.path.join(base, "meta.json"), 0, n - 1, 1, os.path.join(base, "pass"), w, h))
    if "code" in todo:
        fr = os.path.join(HERE, "final_render.py")
        run([py, fr, "spawn"]); run([py, fr, "fight", 0, 239]); run([py, fr, "dissolve"])
    if "reel" in todo:
        run([py, os.path.join(HERE, "motion_panel.py")])
        print("reel ->", os.path.join(config.ANIM, "fight_reel_code.mp4"))


if __name__ == "__main__":
    main()
