<div align="center">

# ASCII Fighter Clash

**Two 3D fighters made of living code.** They knit themselves together out of a swarm of glyphs, trade blows without a pause, and scatter into code when their fists collide.

<img src="media/hero.gif" width="320" alt="ASCII Fighter Clash: code fighters trading blows, with motion.py scrolling below">

`1080×1920 · 24 fps · 14 s` · [full reel (720p)](media/reel_720.mp4)

</div>

---

## What it is

A procedural pipeline that turns rigged 3D characters into a **code-field render**. Every glyph is anchored to a point on the body surface in world space, so the code flows *along* the fighters and keeps sticking to them while the camera orbits. Nothing is a filter over a video, and no image or video generation model is involved.

| | |
|---|---|
| 🧍 **Real 3D anatomy** | MakeHuman CC0 base mesh, shaped with muscle and proportion morph targets, posed with a 163-bone skeleton and linear-blend skinning |
| ✊ **Real fists** | finger bones curled joint by joint; the thumb folds over the knuckles |
| 💇 **Layered anime hair** | flattened, tapered locks swept along the scalp: a shaggy cut for KAI, a flame-up cut for RHO |
| 🥋 **Choreography** | non-stop exchange: a beat every 0.28 s (straight → block, hook → slip, counter), plus two fist-to-fist clashes |
| 🎥 **Orbiting camera** | one full turn per loop, pushing in at each clash on a front-3/4 diagonal |
| 🔣 **Code-field render** | surface-anchored flowing code + depth-sized 3D glyph particles, lit from surface normals |
| 💥 **VFX in code** | impact bursts, the fists' code scattering and re-forming, fist trails, sparse ambient dust |
| 🔁 **Seamless** | spawn → fight → dissolve; the flow pattern is periodic over the loop |

<table>
<tr>
<td><img src="media/clash_frame.jpg" width="260"></td>
<td><img src="media/render_3d_vs_code.jpg" width="520"></td>
</tr>
<tr><td align="center"><sub>clash frame</sub></td><td align="center"><sub>same camera: Blender source vs. code render</sub></td></tr>
</table>

## How it works

```mermaid
flowchart LR
    A["MakeHuman CC0<br/>base mesh + targets"] --> B["character.py<br/>body · face · hair · clothes"]
    B --> C["anim.py<br/>choreography · IK · fists<br/>orbit camera"]
    C --> D["render_frames_bpy.py<br/>Blender data passes<br/>normal · depth · id · position"]
    D --> E["anim_code.py<br/>code-field render + VFX"]
    E --> F["motion_panel.py<br/>reel with motion.py panel"]
```

1. **Model** (`body.py`, `character.py`): two distinct builds come from the CC0 base mesh: lean KAI and heavy RHO. Anime eyes and brows, layered hair locks, and clothing shells (vest, fitted tee, pants, belt or sash, fingerless gloves, ridged hand wraps, shoes) are added on top. Every piece inherits skin weights, so one skeleton drives everything.
2. **Pose & animate** (`pose.py`, `anim.py`): two-bone IK for arms and legs, a torso twist and lean, real finger curls, and a head that tracks the opponent. Named states (guard / punch / hook / block / dodge / clash) are blended on a beat schedule. The fighters stay in fixed world positions so their fists meet exactly at the clash point.
3. **Data passes** (`render_frames_bpy.py`): Blender renders the passes the glyphs need, not a beauty image: camera-space normals, depth, a flat material-ID pass, and world position. These use one sample each with no anti-aliasing blend into the background.
4. **Code field** (`code_render.py`, `anim_code.py`):
   - **Surface code**: glyph cells pick their character from the *world-space* surface position. Code streams flow down the body, with bright stream heads.
   - **3D particles**: barycentric samples, fixed on the mesh, are projected with the real camera. They are depth-tested against the Z-buffer and sized and brightened by depth, and they drift a little off the surface.
   - **Lighting** comes from the normals (key light + rim) times material albedo. Silhouettes keep a minimum brightness, so shadows never erase the anatomy.
   - **Palette**: electric blue for KAI, orange and gold for RHO, with white reserved for rims and highlights.
5. **Reel** (`motion_panel.py`): the animation sits on top. Below it, `motion.py` scrolls to the function that is playing on screen (`spawn()`, `exchange()`, `block()`, `slip()`, `clash()`, `reform()`, `orbit()`, `dissolve()`).

## Quick start

```bash
git clone https://github.com/zbird0/ascii-fighter-clash.git
cd ascii-fighter-clash
pip install -r requirements.txt
./scripts/setup_data.sh            # Windows: powershell -File scripts\setup_data.ps1
```

You need Blender for the data passes. Either install Blender 4.2+ and point `FIGHT_BLENDER` at it, or `pip install bpy` (needs a Python 3.13 environment).

```bash
# CPU
python pipeline/run_all.py

# NVIDIA RTX GPU (much faster for the passes)
FIGHT_BLENDER="C:/Program Files/Blender Foundation/Blender 4.2/blender.exe" FIGHT_DEVICE=OPTIX python pipeline/run_all.py

# resume from a stage
python pipeline/run_all.py --from code
```

Output: `out/anim/fight_reel_code.mp4`. The final frames without the code panel are in `out/anim/final/`.

### Configuration

| env var | default | meaning |
|---|---|---|
| `FIGHT_BLENDER` | `blender` on PATH, else `python` | Blender executable, or a Python that can `import bpy` |
| `FIGHT_DEVICE` | `CPU` | `CPU`, `CUDA` or `OPTIX` for the Cycles passes |
| `FIGHT_DATA` | `./data` | where `setup_data` puts the MakeHuman assets |
| `FIGHT_OUT` | `./out` | all generated meshes, passes and frames |
| `FIGHT_FONT` / `FIGHT_FONT_REGULAR` | DejaVu Sans Mono → Consolas → Menlo | glyph font / code-panel font |

## Look development

Three render approaches were tested before animating. The hybrid (C) was chosen.

<img src="media/approaches_abc.jpg" alt="A surface code, B 3D glyph particles, C hybrid">

ASCII-free control renders were used to validate anatomy, hair and clothing from the front, at 45° and from the side:

<img src="media/characters_3d.jpg" width="720" alt="3D control renders of both fighters">

## Repository layout

```
pipeline/
  config.py              paths, Blender command, GPU device, fonts
  mhkit.py               MakeHuman loader: targets, skeleton, weights, forward kinematics + skinning
  body.py                macro/muscle target mixes for the two builds
  character.py           eyes, brows, layered hair, clothing shells, wraps, shoes
  pose.py                two-bone IK, fists, torso, head look
  fight.py               clash pose + world placement
  anim.py                choreography, beat schedule, orbit camera, per-frame meshes
  looks.py               materials, lights, material IDs
  render_bpy.py          single-shot Blender renders (beauty + data passes)
  render_frames_bpy.py   batch data passes for the animation (one Blender process)
  glyphs.py              character grid, glyph atlas, Sobel edges, edge thinning, edge glyphs
  code_render.py         code-field renderer (surface grid, particles, glow)
  anim_code.py           per-frame render: spawn/dissolve, dispersal, trails, events
  final_render.py        spawn + fight + dissolve frames
  motion_panel.py        reel layout with the scrolling motion.py panel
  run_all.py             runs everything in order
scripts/                 data setup (bash / PowerShell)
media/                   README images and the reel
```

## Credits & licences

- **Human base mesh, morph targets, skeleton and weights**: [MakeHuman](https://github.com/makehumancommunity/makehuman), released as **CC0**. They are downloaded by `setup_data`, not redistributed here.
- **Blender** (GPL) is used as a renderer only.
- **This repository's own code**: MIT, see [LICENSE](LICENSE).

