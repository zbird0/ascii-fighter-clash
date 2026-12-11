"""Reel layout like the reference: animation on top, a header bar, and motion.py scrolling in sync with the stage."""
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import ANIM, FONT_REGULAR
SRC = ANIM + "final" + os.sep
OUT = ANIM + "reel" + os.sep
os.makedirs(OUT, exist_ok=True)
W, H, FPS, NF = 1080, 1920, 24, 336
TOP, CROP_Y = 1270, 480

CODE = '''import numpy as np

def smooth(x):
    x = min(1, max(0, x))
    return x*x*(3 - 2*x)

def spawn(t):
    # code swarms in and knits two fighters
    kai = smooth(t / 2.0)
    rho = smooth((t - 0.5) / 2.0)
    return kai, rho

def exchange(t):
    # a beat every .28 s, never a pause
    beat = int(t / 0.28)
    attacker = ("kai", "rho")[beat % 2]
    return attacker, smooth((t % 0.28) / 0.14)

def block(t):
    return smooth((t % 0.28) / 0.1)

def slip(t):
    lean = -0.12
    return lean * smooth((t % 0.28) / 0.12)

def clash(t, hit=2.3):
    # fists meet, the code scatters
    age = max(0, t - hit)
    burst = np.exp(-age / 0.5)
    return burst

def reform(t, hit=2.3):
    return 1 - clash(t, hit)

def orbit(t):
    # one full turn around the fight
    return 360 * (t / 10) + 90 * np.sin(np.pi * t / 10)

def dissolve(t):
    return 1 - smooth((t - 12.5) / 1.5)
'''.split("\n")


def find(name):
    for i, l in enumerate(CODE):
        if l.startswith("def " + name):
            return i
    return 0


# (start time, function name) — the panel scrolls to the function that is playing
STAGES = [(0.0, "spawn"), (2.5, "exchange"), (3.2, "block"), (3.8, "slip"), (4.65, "clash"), (5.3, "reform"),
          (5.9, "orbit"), (6.8, "exchange"), (7.6, "block"), (8.4, "slip"), (9.65, "clash"), (10.3, "reform"),
          (11.0, "exchange"), (12.5, "dissolve")]

F_CODE = ImageFont.truetype(FONT_REGULAR, 25)
F_HEAD = ImageFont.truetype(FONT_REGULAR, 22)
LH = 38
KW = {"def", "return", "import", "as", "for", "in", "if", "max", "min", "int"}
C_TXT, C_KW, C_NUM, C_COM, C_STR, C_LN = (205, 214, 222), (120, 200, 255), (255, 176, 90), (98, 120, 130), (255, 205, 120), (70, 84, 92)


def colour_tokens(line):
    if line.strip().startswith("#"):
        return [(line, C_COM)]
    out, word = [], ""
    for ch in line + " ":
        if ch.isalnum() or ch in "_.":
            word += ch
            continue
        if word:
            c = C_KW if word in KW else C_NUM if word.replace(".", "").isdigit() else C_TXT
            out.append((word, c)); word = ""
        out.append((ch, C_STR if ch == '"' else C_TXT))
    return out


def panel(t):
    img = Image.new("RGB", (W, H - TOP), (6, 10, 14))
    d = ImageDraw.Draw(img)
    # header bar (as in the reference)
    d.rectangle([0, 0, W, 58], fill=(4, 7, 10))
    d.text((28, 16), "ascii fighter clash", fill=(200, 210, 215), font=F_HEAD)
    right = "ascii / %02d" % int(t + 1)
    d.text((W - 28 - d.textlength(right, font=F_HEAD), 16), right, fill=(120, 135, 140), font=F_HEAD)
    d.line([0, 58, W, 58], fill=(22, 32, 38), width=2)
    d.text((28, 72), "motion.py", fill=(150, 165, 170), font=F_HEAD)
    # which function is playing; smooth scroll so it sits near the top
    k = max(i for i, (ts, _) in enumerate(STAGES) if ts <= t)
    line0 = find(STAGES[k][1])
    prev = find(STAGES[k - 1][1]) if k > 0 else line0
    a = min(1.0, (t - STAGES[k][0]) / 0.45)
    a = a * a * (3 - 2 * a)
    top_line = (prev + (line0 - prev) * a) - 1.0
    y0 = 118
    n_vis = (H - TOP - y0) // LH + 2
    first = int(np.floor(top_line))
    frac = top_line - first
    # active line steps through the function body
    end = next((i for i in range(line0 + 1, len(CODE)) if CODE[i].startswith("def ")), len(CODE)) - 1
    dur = (STAGES[k + 1][0] if k + 1 < len(STAGES) else 14.0) - STAGES[k][0]
    active = line0 + min(end - line0, int((t - STAGES[k][0]) / max(dur, 1e-3) * (end - line0 + 1)))
    for r in range(-1, n_vis):
        li = first + r
        y = y0 + (r - frac) * LH
        if li < 0 or li >= len(CODE) or y < y0 - LH or y > H - TOP:
            continue
        if li == active:
            d.rectangle([0, y - 4, W, y + LH - 8], fill=(14, 26, 34))
            d.rectangle([0, y - 4, 4, y + LH - 8], fill=(60, 190, 255))
        d.text((28, y), "%02d" % (li + 1), fill=C_LN if li != active else (150, 200, 230), font=F_CODE)
        x = 92
        for tok, c in colour_tokens(CODE[li]):
            d.text((x, y), tok, fill=c, font=F_CODE)
            x += d.textlength(tok, font=F_CODE)
        if li == active and int(t * 2.4) % 2 == 0:                   # blinking cursor
            d.rectangle([x + 4, y + 2, x + 16, y + 28], fill=(120, 200, 255))
    d.rectangle([0, 60, W, y0 - 6], fill=(6, 10, 14))                 # keep the tab label clear of scrolled lines
    d.text((28, 72), "motion.py", fill=(150, 165, 170), font=F_HEAD)
    # fade top/bottom edges of the code window
    a_img = np.asarray(img).astype(np.float64)
    for yy in range(y0, y0 + 30):
        a_img[yy] *= (yy - y0) / 30
    for yy in range(H - TOP - 50, H - TOP):
        a_img[yy] *= (H - TOP - yy) / 50
    return Image.fromarray(a_img.astype(np.uint8))


for i in range(NF):
    t = i / FPS
    frame = Image.open(SRC + "f%03d.png" % i).convert("RGB").crop((0, CROP_Y, W, CROP_Y + TOP))
    canvas = Image.new("RGB", (W, H))
    canvas.paste(frame, (0, 0))
    canvas.paste(panel(t), (0, TOP))
    canvas.save(OUT + "f%03d.png" % i)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", OUT + "f%03d.png", "-c:v", "libx264", "-preset",
                "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", ANIM + "fight_reel_code.mp4"])
print("done")
