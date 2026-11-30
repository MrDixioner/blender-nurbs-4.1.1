"""History fillets find their edges by the edges' curves, not their middles
(worker._EdgeMatch). A box pushed 0.3 longer, its long top front edge filleted,
then the push cut back to 0.05: the fillet's stored point (the edge's middle
when it was picked) still lies on that edge, but the middle of the front right
vertical edge is now nearer to it -- matching by middles rounded that edge
instead. Also the Set Origin case of Blend Files/fillet change issue .blend
(a stored point slid along its edge) and a point where two edges meet:
    blender -b --factory-startup --python tests/test_fillet_curve_match.py"""
import json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, steps, store, subsel
from blender_nurbs.kernel import worker as W

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ctx.scene.nproto_settings.construction_history = True
WD, DP, HT = 0.335, 0.1529, 0.1005
x, y, z = WD / 2, DP / 2, HT / 2
R = 0.02


def edge_near(o, q):
    polys = subsel._edge_polys(o)
    return min(range(len(polys)), key=lambda i: subsel._dist_poly(polys[i], np.array(q)) if polys[i] is not None else 1e9)


def body(push, fillet_at):
    """A box, its right end pushed out by push (none for 0), the edge at fillet_at rounded."""
    bpy.ops.nproto.add_primitive(kind="BOX", width=WD, depth=DP, height=HT)
    o = ctx.active_object
    if push:
        bpy.ops.nproto.push_pull(faces=json.dumps([[o.name, [x, 0.0, 0.0]]]), distance=push)
    bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{edge_near(o, fillet_at)}"]]), radius=R)
    return o


def vol(o):
    return abs(store.get_brep(o).volume(1e-6))


# the push cut back: the fillet stays on the long top front edge
B = body(0.3, (0.15, -y, z))
raw = json.loads(B[features.PROP_STACK])
raw[0]["params"]["distance"] = 0.05
B[features.PROP_STACK] = json.dumps(raw)
features.rebuild(B, ctx, force=True)
ref = body(0.05, (0.0, -y, z))
check("push cut back: the fillet still rounds the top front edge (as one built on the short box)",
      store.get_brep(B).face_count() == store.get_brep(ref).face_count() and abs(vol(B) - vol(ref)) < 1e-6 * vol(ref)
      and not steps.doubtful_steps(B), (vol(B), vol(ref), steps.doubtful_steps(B)))

# the old rule would have taken the vertical edge: its middle is nearer the stored point
pre = store.brep_from_text(steps.APPLY["push_pull"](B, features.base_text(B), [], raw[0]["params"]))
q = np.array(raw[1]["params"]["mids_local"][0], float)
E = pre.edges()
mids = np.array([W._edge_mid(e) for e in E], float)
by_mid = int(np.argmin(np.linalg.norm(mids - q, axis=1)))
shared = [i for i, e in enumerate(E) if len(e.faces()) == 2]
i, d1, d2 = W._EdgeMatch(E, mids, shared, 1.0).nearest(q)
check("the case: nearest middle is the vertical edge, nearest curve the top front edge",
      abs(mids[by_mid][2]) < 1e-6 and abs(mids[i][2] - z) < 1e-6 and abs(mids[i][1] + y) < 1e-6 and d1 < 1e-6,
      (mids[by_mid], mids[i], d1, d2))

# a stored point slid along its edge (an old Set Origin): the same edge
C = body(0.0, (0.0, -y, z))
v0 = vol(C)
raw = json.loads(C[features.PROP_STACK])
raw[0]["params"]["mids_local"] = [[0.1143, -y, z]]
C[features.PROP_STACK] = json.dumps(raw)
features.rebuild(C, ctx, force=True)
check("a point slid along its edge: the same edge rounded, not doubtful",
      abs(vol(C) - v0) < 1e-6 * v0 and not steps.doubtful_steps(C), (vol(C), v0, steps.doubtful_steps(C)))

# a point where edges meet (a corner): equally near, the nearer middle wins
corner = np.array([x, -y, z])
bb = store.brep_from_text(features.base_text(C))
E = bb.edges()
mids = np.array([W._edge_mid(e) for e in E], float)
shared = [k for k, e in enumerate(E) if len(e.faces()) == 2]
q = corner + np.array([-0.001, 0.0, 0.0])                   # just off the corner along the top front edge
i, d1, d2 = W._EdgeMatch(E, mids, shared, 1.0).nearest(q)
k, _, _ = W._EdgeMatch(E, mids, shared, 1.0).nearest(corner + np.array([0.0, 0.0, -0.001]))
check("near a corner: the edge the point lies on", abs(mids[i][2] - z) < 1e-6 and abs(mids[i][1] + y) < 1e-6
      and abs(mids[k][0] - x) < 1e-6 and abs(mids[k][1] + y) < 1e-6, (mids[i], mids[k]))
i, d1, d2 = W._EdgeMatch(E, mids, shared, 1.0).nearest(corner)
check("at a corner: three edges equally near, the one with the nearest middle",
      d1 < 1e-6 and d2 < 1e-6 and int(np.argmin([np.linalg.norm(mids[k] - corner) if k in shared else 9 for k in range(len(E))])) == i,
      (mids[i], d1, d2))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
