"""Re-pick (repick.py): the edges / faces of a history step set again on the
body as it is before the step, and rebuilds marking steps whose stored picks
may have jumped (Blend Files/fillet change issue .blend: fillet 2's edge points
4.5" off after Set Origin, so it rounded the wrong edges):
    blender -b --factory-startup --python tests/test_repick.py"""
import json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, repick, steps, store, subsel

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ctx.scene.nproto_settings.construction_history = True
IN = 0.0254
WD, DP, HT = 0.335, 0.1529, 0.1005
x, y, z = WD / 2, DP / 2, HT / 2
bpy.ops.nproto.add_primitive(kind="BOX", width=WD, depth=DP, height=HT)
B = ctx.active_object

def edge_near(o, q):
    polys = subsel._edge_polys(o)
    return min(range(len(polys)), key=lambda i: subsel._dist_poly(polys[i], np.array(q)) if polys[i] is not None else 1e9)

def fillet(o, pts, r):
    return bpy.ops.nproto.edge_fillet(inputs=json.dumps([[o.name, f"E{edge_near(o, q)}"] for q in pts]), radius=r)

ARC = (x, -y + 2 * IN * (1 - 0.7071), z - 2 * IN * (1 - 0.7071))
RIGHT_END = [ARC, (x, -y, (-z + z - 2 * IN) / 2), (x, (-y + 2 * IN + y) / 2, z)]
r = [fillet(B, [(0, -y, z)], 2 * IN), fillet(B, RIGHT_END, IN),
     bpy.ops.nproto.push_pull(faces=json.dumps([[B.name, [-x, 0.0, 0.0]]]), distance=9 * IN)]
nf, vol = store.get_brep(B).face_count(), abs(store.get_brep(B).volume(1e-6))
good_mids = json.loads(B[features.PROP_STACK])[1]["params"]["mids_local"]
check("box, two fillets, a push", all(x == {'FINISHED'} for x in r) and nf == 10 and not steps.doubtful_steps(B),
      (r, nf, steps.doubtful_steps(B)))

# fillet 2's picks stale as in the file (4.5" off): the rebuild takes other edges, and says so
raw = json.loads(B[features.PROP_STACK])
raw[1]["params"]["mids_local"] = [[m[0] + 4.5 * IN, m[1], m[2]] for m in good_mids]
B[features.PROP_STACK] = json.dumps(raw)
features.rebuild(B, ctx, force=True)
check("stale picks: the rebuild marks the step as doubtful", 1 in steps.doubtful_steps(B)
      and 0 not in steps.doubtful_steps(B) and 2 not in steps.doubtful_steps(B), steps.doubtful_steps(B))

# Re-pick step 2: the body before it (box + fillet 1), the step's present picks picked
rims0 = B.get(steps.PROP_RIMS)
temp = repick.start(ctx, B, 1)
tb = store.get_brep(temp)
check("re-pick: a stand-in holds the body before the step, the body hidden",
      temp is not None and tb.face_count() == 7 and B.hide_get() and ctx.view_layer.objects.active == temp
      and subsel.mode() == "EDGE" and len(repick.picked()) >= 1 and B.get(steps.PROP_RIMS) == rims0,
      (tb.face_count(), B.hide_get(), subsel.mode(), repick.picked()))
st, _ = repick.status_lines()
check("re-pick: the stale picks are reported", any("3 of 3 picks were off" in t for t in repick.status_lines()[1]),
      repick.status_lines())
want = [edge_near(temp, q) for q in RIGHT_END]
subsel.set_picks(temp, "EDGE", want)
okp, msg = repick.apply(ctx)
b = store.get_brep(B)
check("re-pick applied: the right end rounded again, the step no longer doubtful",
      okp and b.face_count() == nf and abs(abs(b.volume(1e-6)) - vol) < 1e-6 * vol and not steps.doubtful_steps(B),
      (okp, msg, b.face_count(), steps.doubtful_steps(B)))
check("re-pick applied: stand-in gone, body shown and active, Body mode back",
      not repick.active() and not any(repick.PROP_OF in o for o in bpy.data.objects) and not B.hide_get()
      and ctx.view_layer.objects.active == B and subsel.mode() == "BODY")
new_mids = json.loads(B[features.PROP_STACK])[1]["params"]["mids_local"]
check("re-pick applied: the step's edge points are the edges' midpoints",
      len(new_mids) == 3 and max(min(np.linalg.norm(np.array(a) - np.array(g)) for g in good_mids)
                                 for a in new_mids) < 1e-6, new_mids)

# Cancel leaves the step alone
before = B[features.PROP_STACK]
repick.start(ctx, B, 1)
subsel.set_picks(bpy.data.objects[repick.SESSION["temp"]], "EDGE", [0])
repick.cancel(ctx)
check("re-pick cancelled: the step as it was, stand-in gone, body shown",
      B[features.PROP_STACK] == before and not repick.active() and not B.hide_get()
      and not any(repick.PROP_OF in o for o in bpy.data.objects))

# nothing picked: refused, the session stays
repick.start(ctx, B, 1)
subsel.set_picks(bpy.data.objects[repick.SESSION["temp"]], "EDGE", [])
okp, msg = repick.apply(ctx)
check("re-pick with nothing picked: refused, still picking", not okp and repick.active(), msg)
repick.cancel(ctx)

# a face step: Push on the back face instead of the left one
temp = repick.start(ctx, B, 2)
check("re-pick of a face step: Face mode, its face picked", subsel.mode() == "FACE"
      and len(repick.picked()) == 1, repick.picked())
fb = store.get_brep(temp).faces()
back = min(range(len(fb)), key=lambda i: fb[i].closest_point((-0.05, y, 0.0))[1])
subsel.set_picks(temp, "FACE", [back])
okp, msg = repick.apply(ctx)
p2 = json.loads(B[features.PROP_STACK])[2]["params"]
bb = store.get_brep(B).bounding_box()
check("re-pick of a face step: pushes the back face now",
      okp and abs(p2["faces_local"][0][1] - y) < 1e-6 and np.allclose(p2["normals_local"][0], (0, 1, 0), atol=1e-6)
      and abs(bb[1][1] - (y + 9 * IN)) < 1e-3 and abs(bb[0][0] + x) < 1e-3, (msg, p2["faces_local"], bb))

# a stand-in saved with the file goes on load (its body shown)
repick.start(ctx, B, 1)
repick.flush_file()
check("file load: a left-over stand-in is removed and the body shown",
      not any(repick.PROP_OF in o for o in bpy.data.objects) and not B.hide_get())

# the operator from the History panel (execute: no modal) and finish buttons
r1 = bpy.ops.nproto.repick_step(name=B.name, index=0)
r2 = bpy.ops.nproto.repick_finish(apply=False)
check("operators: Re-pick and Cancel", r1 == {'FINISHED'} and 'CANCELLED' in r2 and not repick.active(), (r1, r2))
r3 = bpy.ops.nproto.repick_step(name=B.name, index=0)
r4 = bpy.ops.nproto.repick_finish(apply=True)
check("operators: Re-pick and Apply (the same edge)", r3 == {'FINISHED'} and r4 == {'FINISHED'}
      and not repick.active(), (r3, r4))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
