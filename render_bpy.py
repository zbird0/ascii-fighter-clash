"""Blender (bpy) renderer: reads a scene .npz + .json spec, renders beauty + normal + depth + material-id passes.

usage: bvenv/bin/python render_bpy.py scene.json
spec = {
  "meshes": [{"npz": path, "material": name, "subdiv": 1, "smooth": true}],
  "materials": {name: {"color": [r,g,b], "rough": .5, "sss": 0, "emit": 0, "metal": 0, "sheen": 0, "id": [r,g,b]}},
  "lights": [{"type": "AREA"|"SUN"|"POINT", "loc": [...], "target": [...], "energy": W, "color": [...], "size": m}],
  "camera": {"loc": [...], "target": [...], "lens": mm, "ortho": null|scale},
  "res": [w, h], "samples": 32, "out": prefix, "passes": ["beauty", "normal", "depth", "id"],
  "world": [r,g,b], "exposure": 0
}
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def use_device(sc, device):
    """CPU, or CUDA / OPTIX on an NVIDIA card (RTX: OPTIX is fastest)."""
    if device in ("CUDA", "OPTIX", "HIP", "METAL", "ONEAPI"):
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == device
        sc.cycles.device = "GPU"
    else:
        sc.cycles.device = "CPU"


def Y(v):
    """our data is +Y up (+Z = towards the viewer at yaw 0); Blender is +Z up."""
    return (v[0], -v[2], v[1])


def look_at(obj, target):
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name, m):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*m["color"], 1)
    bsdf.inputs["Roughness"].default_value = m.get("rough", 0.5)
    bsdf.inputs["Metallic"].default_value = m.get("metal", 0.0)
    if m.get("sss", 0):
        bsdf.inputs["Subsurface Weight"].default_value = m["sss"]
        bsdf.inputs["Subsurface Radius"].default_value = (0.05, 0.02, 0.01)
    if m.get("sheen", 0):
        bsdf.inputs["Sheen Weight"].default_value = m["sheen"]
    if m.get("coat", 0):
        bsdf.inputs["Coat Weight"].default_value = m["coat"]
    if m.get("emit", 0):
        bsdf.inputs["Emission Color"].default_value = (*m.get("emit_color", m["color"]), 1)
        bsdf.inputs["Emission Strength"].default_value = m["emit"]
    return mat


def emission_material(name, kind, color=None):
    """override materials for data passes."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    if kind == "normal":
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type = "NORMAL"; vt.convert_from = "WORLD"; vt.convert_to = "CAMERA"
        nt.links.new(geo.outputs["Normal"], vt.inputs[0])
        mp = nt.nodes.new("ShaderNodeVectorMath"); mp.operation = "MULTIPLY_ADD"
        mp.inputs[1].default_value = (0.5, 0.5, 0.5); mp.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(vt.outputs[0], mp.inputs[0])
        nt.links.new(mp.outputs[0], em.inputs[0])
    elif kind == "position":
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        mp = nt.nodes.new("ShaderNodeVectorMath"); mp.operation = "MULTIPLY_ADD"
        mp.inputs[1].default_value = (0.1, 0.1, 0.1); mp.inputs[2].default_value = (0.5, 0.5, 0.25)
        nt.links.new(geo.outputs["Position"], mp.inputs[0])
        nt.links.new(mp.outputs[0], em.inputs[0])
    elif kind == "depth":
        cam = nt.nodes.new("ShaderNodeCameraData")
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "DIVIDE"; mul.inputs[1].default_value = 20.0
        nt.links.new(cam.outputs["View Distance"], mul.inputs[0])
        nt.links.new(mul.outputs[0], em.inputs[0])
    else:
        em.inputs[0].default_value = (*color, 1)
    return mat


def main(spec_path):
    spec = json.load(open(spec_path))
    clear()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    from config import DEVICE
    use_device(sc, DEVICE)
    sc.render.resolution_x, sc.render.resolution_y = spec["res"]
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.film_transparent = False
    sc.view_settings.view_transform = spec.get("view", "AgX")
    sc.view_settings.look = spec.get("look", "AgX - Punchy") if spec.get("view", "AgX") == "AgX" else "None"
    sc.view_settings.exposure = spec.get("exposure", 0)
    world = bpy.data.worlds.new("w"); sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (*spec.get("world", [0, 0, 0]), 1)

    mats = {k: make_material(k, v) for k, v in spec["materials"].items()}
    objs = []
    for m in spec["meshes"]:
        d = np.load(m["npz"])
        V, F = d["V"].copy(), d["F"]
        V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
        me = bpy.data.meshes.new(m["npz"])
        me.from_pydata(V.tolist(), [], F.tolist())
        me.update()
        if m.get("smooth", True):
            me.shade_smooth()
        ob = bpy.data.objects.new(me.name, me)
        sc.collection.objects.link(ob)
        ob.data.materials.append(mats[m["material"]])
        if "matidx" in d.files:                                    # multi-material mesh
            names = list(d["matnames"])
            for nm in names[1:]:
                ob.data.materials.append(mats[str(nm)])
            ob.data.materials.clear()
            for nm in names:
                ob.data.materials.append(mats[str(nm)])
            mi = d["matidx"]
            me.polygons.foreach_set("material_index", mi.astype(np.int32))
        if m.get("subdiv", 0):
            mod = ob.modifiers.new("sub", "SUBSURF")
            mod.levels = mod.render_levels = m["subdiv"]
        objs.append((ob, m))

    for i, L in enumerate(spec["lights"]):
        ld = bpy.data.lights.new("L%d" % i, L["type"])
        ld.energy = L["energy"]; ld.color = L.get("color", [1, 1, 1])
        if L["type"] == "AREA":
            ld.size = L.get("size", 1.0)
        if L["type"] == "SUN":
            ld.angle = L.get("angle", 0.05)
        if L["type"] in ("POINT", "SPOT"):
            ld.shadow_soft_size = L.get("size", 0.1)
        lo = bpy.data.objects.new("L%d" % i, ld)
        sc.collection.objects.link(lo)
        lo.location = Y(L["loc"])
        look_at(lo, Y(L.get("target", [0, 1, 0])))

    cd = bpy.data.cameras.new("cam")
    c = spec["camera"]
    if c.get("ortho"):
        cd.type = "ORTHO"; cd.ortho_scale = c["ortho"]
    else:
        cd.lens = c.get("lens", 50)
    cd.sensor_fit = "VERTICAL" if spec["res"][1] > spec["res"][0] else "HORIZONTAL"
    cd.sensor_width = cd.sensor_height = 36
    cd.clip_start = 0.05; cd.clip_end = 100
    co = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(co)
    co.location = Y(c["loc"]); look_at(co, Y(c["target"]))
    sc.camera = co

    out = spec["out"]
    passes = spec.get("passes", ["beauty"])
    if "beauty" in passes:
        sc.cycles.samples = spec.get("samples", 32)
        sc.cycles.use_denoising = True
        sc.render.filter_size = 1.2
        sc.render.filepath = out + "_beauty.png"
        bpy.ops.render.render(write_still=True)
    # data passes: flat emission, no lights needed
    sc.view_settings.view_transform = "Raw"; sc.view_settings.look = "None"; sc.view_settings.exposure = 0
    sc.cycles.use_denoising = False
    sc.cycles.samples = spec.get("data_samples", 1)
    sc.render.filter_size = 0.01                       # no AA blending into the background for data passes
    sc.render.image_settings.color_depth = "16"
    vl = sc.view_layers[0]
    for kind in [p for p in passes if p in ("normal", "depth", "position")]:
        vl.material_override = emission_material("ov_" + kind, kind)
        sc.render.filepath = out + "_%s.png" % kind
        bpy.ops.render.render(write_still=True)
    vl.material_override = None
    if "id" in passes:
        for name, mat in mats.items():
            idm = emission_material("id_" + name, "flat", spec["materials"][name].get("id", [0.5, 0.5, 0.5]))
            for ob, m in objs:
                for k, slot in enumerate(ob.material_slots):
                    if slot.material == mat:
                        ob.material_slots[k].material = idm
        sc.render.filter_size = 0.01
        sc.cycles.samples = 1
        sc.render.image_settings.color_depth = "8"
        sc.render.filepath = out + "_id.png"
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main(sys.argv[-1])
