"""Loft Rails over trim edges: a G2 blend removed from a box comes back as
itself. The hole's edges are kernel trim curves (dense cubic approximations,
a little off G2 at the corners); the loft refits them lightly with exact end
conditions and takes that layout:
    blender -b --factory-startup --python tests/test_loft_trim_refit.py"""
import gzip, json, os, sys
import bpy
import numpy as np
from mathutils import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, loft_rails, store

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
with gzip.open(os.path.join(ROOT, "tests", "data", "loft_trim_g2_blend.json.gz"), "rt") as f:
    data = json.load(f)
M = Matrix.Translation(data["loc"])
box = store.new_object_text(ctx, "Box", data["box"], matrix=M)
fil = store.new_object_text(ctx, "Blend", data["fillet"], matrix=M)
_, ext = store._k()

# the removed blend: degree 5 across, extruded straight along z -> its cross-section
fs = store.get_brep(fil).faces()[0].surface()
u0 = fs.u_domain()[0]
X = np.array([fs.evaluate(u0, v) for v in np.linspace(*fs.v_domain(), 20001)])[:, :2]

# E10 / E8: the straight edges on the side walls, E9: the bottom trim edge (the rail)
inputs = [(box, "E10"), (box, "E9"), (box, "E8")]
params = {"lr_start": "G2", "lr_end": "G2", "lr_ra": "G0", "lr_rb": "G0", "lw_start": 1.0, "lw_end": 1.0,
          "lw_ra": 1.0, "lw_rb": 1.0, "lr_mode": "RAILS", "lr_degree": 0, "lr_spans_u": 0, "lr_spans_v": 0}
g = features.run("loft_rails", inputs, params)
info = dict(loft_rails.LAST_INFO)
s = store.to_brep(g).faces()[0].surface()
d = ext.surface_cvs(s)
(a0, a1), (b0, b1) = s.u_domain(), s.v_domain()
L = np.array([[s.evaluate(a, b) for b in np.linspace(b0, b1, 41)] for a in np.linspace(a0, a1, 9)])
dev = max(float(np.min(np.linalg.norm(X - p[:2], axis=1))) for p in L.reshape(-1, 3))
check("G2 to both side walls", info["angle"] < 0.01 and info["curv"] < 0.01,
      f"angle {info['angle']:.4f} deg, curvature {100 * info['curv']:.2f} %")
check("the trim edges were refit within half the labels' gap tolerance",
      0 < info.get("refit", 0) < 0.5e-4 * 1.66, f"refit {info.get('refit')}")
check("the inputs' own layout held the loft", info.get("matched") is True)
check("a light net: straight along z, one quintic span across",
      (d["degree_u"], d["count_u"]) == (1, 2) and d["degree_v"] == 5 and d["count_v"] == 6,
      f"{d['count_u']}x{d['count_v']} degree {d['degree_u']},{d['degree_v']}")
check("the blend comes back", dev < 1e-4, f"max deviation {dev:.2e}")
check("gap to the inputs bounded", info["gap"] < 1e-4, f"gap {info['gap']:.2e}")

# the Loft tool with one rail goes through the same solver and its labels hold
g2 = features.run("loft", [(box, "E10"), (box, "E8"), (box, "E9")], {"rails": 1, "cont_a": "G2", "cont_b": "G2"})
d2 = ext.surface_cvs(store.to_brep(g2).faces()[0].surface())
check("Loft with a rail: light and within the labels", (d2["count_u"], d2["count_v"]) == (d["count_u"], d["count_v"])
      and not features.LOFT_NOTES, f"{d2['count_u']}x{d2['count_v']} {features.LOFT_NOTES}")

# a fixed degree / span count: the uniform nets used to bulge between the rail
# and the free side (inner rows took zero tangential acceleration across the
# G2 sides, the free side a polyline copy of the rail); now each is the blend
for deg, su, sv in ((5, 0, 0), (5, 1, 2), (5, 2, 2), (5, 3, 3), (3, 0, 0)):
    gf = features.run("loft_rails", inputs, dict(params, lr_degree=deg, lr_spans_u=su, lr_spans_v=sv))
    inf = loft_rails.LAST_INFO
    sf = store.to_brep(gf).faces()[0].surface()
    (c0, c1), (e0, e1) = sf.u_domain(), sf.v_domain()
    Lf = np.array([[sf.evaluate(a, b) for b in np.linspace(e0, e1, 41)] for a in np.linspace(c0, c1, 9)])
    devf = max(float(np.min(np.linalg.norm(X - q[:2], axis=1))) for q in Lf.reshape(-1, 3))
    check(f"degree {deg} spans {su}x{sv}: exact G2, no bulge",
          inf["angle"] < 0.01 and inf["curv"] < 0.01 and devf < 1e-4,
          f"{inf['cvs'][0]}x{inf['cvs'][1]} curvature {100 * inf['curv']:.2f} %, deviation {devf:.2e}")

# refit helper: a straight sampled side is one line; a noisy side refuses
P = np.linspace([0, 0, 0], [1, 2, 0], 30)
sd = loft_rails.Side(P)
r = loft_rails._refit(sd, 1, 1e-6, [None, None])
check("a line refits as degree 1", r is not None and r.degree == 1 and r.knots == [])
rng = np.random.default_rng(1)
Pn = np.column_stack([np.linspace(0, 1, 40), 0.05 * rng.standard_normal(40), np.zeros(40)])
check("a ragged side has no light refit", loft_rails._refit(loft_rails.Side(Pn), 1, 1e-4, [None, None]) is None)

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
