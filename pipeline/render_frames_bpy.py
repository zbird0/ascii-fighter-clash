"""Batch data passes for the animation in ONE Blender process.
usage: bvenv/bin/python render_frames_bpy.py meta.json first last step outdir W H
Per frame: update vertex positions + camera, render id (flat emission), normal, depth, position (overrides)."""
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DEVICE  # noqa: E402
from render_bpy import Y, emission_material, look_at, use_device  # noqa: E402
import looks as Lk  # noqa: E402

meta_p, a, b, step, outdir, W, H = sys.argv[-7:]
a, b, step, W, H = int(a), int(b), int(step), int(W), int(H)
meta = json.load(open(meta_p))
os.makedirs(outdir, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"; use_device(sc, DEVICE); sc.cycles.samples = 1; sc.cycles.use_denoising = False
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.filter_size = 0.01
sc.view_settings.view_transform = "Raw"; sc.view_settings.look = "None"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_depth = "16"
sc.cycles.max_bounces = 0
world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)

idm = {k: emission_material("id_" + k, "flat", v["id"]) for k, v in Lk.MATS.items()}
f0 = np.load(os.path.join(os.path.dirname(meta_p), "mesh", "f%03d.npz" % a))
objs = {}
for name, info in meta["pieces"].items():
    F = np.load(info["F"])
    V = f0[name].astype(np.float64)
    Vb = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
    me = bpy.data.meshes.new(name); me.from_pydata(Vb.tolist(), [], F.tolist()); me.update(); me.shade_smooth()
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    if info.get("matidx"):
        for nm in info["matnames"]:
            ob.data.materials.append(idm[nm])
        mi = np.load(info["F"].replace("/F_", "/M_"))
        me.polygons.foreach_set("material_index", mi.astype(np.int32))
    else:
        ob.data.materials.append(idm[info["material"]])
    if info.get("subdiv", 0):
        mod = ob.modifiers.new("sub", "SUBSURF"); mod.levels = mod.render_levels = 1
    objs[name] = ob

cd = bpy.data.cameras.new("cam"); cd.sensor_fit = "VERTICAL"; cd.sensor_width = cd.sensor_height = 36; cd.clip_start = 0.05
co = bpy.data.objects.new("cam", cd); sc.collection.objects.link(co); sc.camera = co
ovr = {k: emission_material("ov_" + k, k) for k in ("normal", "depth", "position")}
vl = sc.view_layers[0]
for i in range(a, b + 1, step):
    d = np.load(os.path.join(os.path.dirname(meta_p), "mesh", "f%03d.npz" % i))
    for name, ob in objs.items():
        V = d[name].astype(np.float64)
        Vb = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
        ob.data.vertices.foreach_set("co", Vb.ravel())
        ob.data.update()
    c = meta["cams"][i]
    cd.lens = c["lens"]; co.location = Y(c["loc"]); look_at(co, Y(c["target"]))
    pre = os.path.join(outdir, "f%03d" % i)
    vl.material_override = None
    sc.render.image_settings.color_depth = "8"
    sc.render.filepath = pre + "_id.png"; bpy.ops.render.render(write_still=True)
    sc.render.image_settings.color_depth = "16"
    for k, m in ovr.items():
        vl.material_override = m
        sc.render.filepath = pre + "_%s.png" % k; bpy.ops.render.render(write_still=True)
    print("done", i, flush=True)
