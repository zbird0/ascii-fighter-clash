"""Paths and switches for the whole pipeline. Override anything with environment variables."""
import os
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("FIGHT_DATA", os.path.join(ROOT, "data"))
MAKEHUMAN = os.environ.get("FIGHT_MAKEHUMAN", os.path.join(DATA, "makehuman", "makehuman", "data"))
OUT = os.environ.get("FIGHT_OUT", os.path.join(ROOT, "out"))
ANIM = os.path.join(OUT, "anim") + os.sep

# Blender: either a Python that can `import bpy` (pip install bpy) or a blender executable.
BLENDER = os.environ.get("FIGHT_BLENDER", shutil.which("blender") or "python")
# Cycles device for the data passes: CPU, CUDA or OPTIX (RTX cards: OPTIX)
DEVICE = os.environ.get("FIGHT_DEVICE", "CPU").upper()

_FONTS = [
    os.environ.get("FIGHT_FONT", ""),
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]
_FONTS_REG = [
    os.environ.get("FIGHT_FONT_REGULAR", ""),
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]
FONT = next((f for f in _FONTS if f and os.path.isfile(f)), None)
FONT_REGULAR = next((f for f in _FONTS_REG if f and os.path.isfile(f)), FONT)


def blender_cmd(script, *args):
    """command line that runs a bpy script with either flavour of Blender."""
    exe = os.path.basename(BLENDER).lower()
    if exe.startswith("blender"):
        return [BLENDER, "-b", "--factory-startup", "--python", script, "--", *map(str, args)]
    return [BLENDER, script, *map(str, args)]
