import os, sys, numpy as np, anim_code as AC
from config import OUT
F = os.path.join(OUT, "anim", "final") + os.sep
BASE_S = os.path.join(OUT, "anim_s") + os.sep
BASE_D = os.path.join(OUT, "anim_d") + os.sep
os.makedirs(F, exist_ok=True)
S = AC.make_samples()
part = sys.argv[1]
if part == "fight":
    a, b = int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(AC.A + "code", exist_ok=True)
    for i in range(a, b + 1):
        AC.render_frame(i, S)
        os.replace(AC.A + "code/f%03d.png" % i, F + "f%03d.png" % (60 + i))
        print("fight", i, flush=True)
elif part == "spawn":
    for k in range(60):
        p = min(1.0, k / 52.0)
        AC.render_spawn(k, S, BASE_S, -2.5 + k / 24, p, F + "f%03d.png" % k)
        print("spawn", k, flush=True)
else:
    for k in range(36):
        p = 1.0 - min(1.0, (k + 1) / 34.0)
        AC.render_spawn(k, S, BASE_D, 10 + k / 24, p, F + "f%03d.png" % (300 + k), outward=True)
        print("dissolve", k, flush=True)
