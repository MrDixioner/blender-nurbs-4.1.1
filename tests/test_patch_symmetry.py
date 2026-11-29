"""Patch on a mirror-symmetric opening with only two sharp corners: the two
made-up corners of its four-sided base sit in the middle of each side, and
the net comes out mirror-symmetric:
    blender -b --factory-startup --python tests/test_patch_symmetry.py"""
import json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, patch as pt

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

def nurbs(name, pts):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts): p.co = (*c, 1.0)
    sp.order_u = 4; sp.use_endpoint_u = True
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o); return o

# both sides mirror-symmetric about x = 0, the lower one longer (so quarter
# lengths of the loop miss the middle of either side), meeting at sharp corners
t = np.linspace(-1, 1, 9)
top = nurbs("SymTop", [(float(x), 0.1 * (1 - x * x), 0.25 * (1 - x * x)) for x in t])
bot = nurbs("SymBot", [(float(x), -0.3 * (1 - x * x), -0.9 * (1 - x ** 4)) for x in t])
inputs = [(top, "S0"), (bot, "S0")]
params = {"cont": ["G0", "G0"], "pt_cvs": 24, "pt_degree": 5, "pt_method": "QUAD"}

sides, order, _, _, size = pt.loop_sides(inputs, params)
P, cum = pt._flat_loop(sides)
idx = pt.corners(sides)[0]
lp = pt.loop_points(sides, order, idx)
J = pt.junctions(sides, order)
made = [c for c, i in zip(lp, idx) if i not in J]
check("patch, two sharp corners: the other two corners of the base in the middle of each side",
      len(made) == 2 and sorted(c[0] for c in made) == [0, 1] and all(abs(c[1] - 0.5) < 1e-3 for c in made),
      [(c[0], c[1]) for c in lp])

G, U, _ = pt.solve_quad(sides, [0, 0], n=(24, 24), p=5, fair=1.0, idx=idx, report={})
X = G.reshape(-1, 3)
d = np.min(np.linalg.norm((X * [-1, 1, 1])[:, None] - X[None], axis=2), axis=1)
check("patch on a mirror-symmetric opening: the net is its own mirror image",
      float(d.max()) < 1e-4 * size, f"{d.max() / size:.1e} of the size")

features.run("patch", inputs, params)
check("patch build reports the same corners", [c[:2] for c in pt.info.get("corners", [])] == [c[:2] for c in lp],
      pt.info.get("corners"))

# one sharp corner: the other three at quarter lengths from it (as before)
drop = nurbs("SymDrop", [(float(np.sin(a)) * (1 - np.cos(a)) * 0.6, 0.0, float(np.cos(a)))
                         for a in np.linspace(0, 2 * np.pi, 17)])
drop.data.splines[0].use_endpoint_u = True
s1, o1, _, _, _ = pt.loop_sides([(drop, "S0")], {"cont": ["G0"]})
_, c1 = pt._flat_loop(s1)
i1 = pt.corners(s1)[0]
fr = sorted(float(c1[i] / c1[-1]) % 1.0 for i in i1)
check("patch, one sharp corner (the drop's tip): the rest about quarter lengths from it, mirror-placed",
      fr[0] < 1e-9 and abs(fr[2] - 0.5) < 0.01 and abs(fr[1] + fr[3] - 1.0) < 0.01 and abs(fr[1] - 0.25) < 0.02,
      [round(f, 3) for f in fr])

# a notch: an arc over the top of a dome closed by three short edges below it,
# mirror-symmetric (the reported file's loop as sampled, in units of its half
# width, starting at a corner beside the arc). The arc is half the loop, so
# the quarter-length probe patch folds over and reads the two corners of one
# side as reflex: the base took only the other side's corners and the net
# came out lopsided. Reflex only where the loop's overall plane agrees.
class _Side:
    def __init__(self, P): self.P = np.array(P, float)
with open(os.path.join(ROOT, "tests", "data", "patch_notch_loop.json")) as fh:
    notch = [_Side(P) for P in json.load(fh)]
i2 = pt.corners(notch)[0]
J2 = pt.junctions(notch, None)
Pn, _ = pt._flat_loop(notch)
check("patch on a symmetric notch over a dome: the four junctions are the corners (mirror-placed)",
      sorted(i2) == sorted(J2), [np.round(Pn[i], 3).tolist() for i in sorted(i2)])

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
