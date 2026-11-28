"""Set Origin after history steps: the edges / faces the steps were picked on
move with the B-rep. A box, a 2" fillet on its top front edge, a 1" fillet
round the right end (three edges), a 9" Push, then Origin to Geometry: the
steps' stored points stayed where they were in local space, 4.5" off their
edges, so turning the first fillet into a Blend made the second one pick the
wrong edges (Blend Files/fillet change issue .blend):
    blender -b --factory-startup --python tests/test_pivot_steps.py"""
import json, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, store, steps
from blender_nurbs.kernel import worker as W

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
ctx.scene.nproto_settings.construction_history = True
IN = 0.0254
WD, DP, HT = 0.335, 0.1529, 0.1005
bpy.ops.nproto.add_primitive(kind="BOX", width=WD, depth=DP, height=HT)
B = ctx.active_object
B.location = (0.3, -0.2, 0.05)
ctx.view_layer.update()

def mids(o):
    out = []
    for e in store.get_brep(o).edges():
        m = W._edge_mid(e)
        out.append(np.array(m) if m is not None else np.full(3, np.inf))
    return np.array(out)

def edge_near(o, q):
    return int(np.argmin(np.linalg.norm(mids(o) - np.array(q), axis=1)))

def world(o, q):
    M = np.array(o.matrix_world)
    return list(M[:3, :3] @ np.array(q) + M[:3, 3])

def fillet(o, pts, r):
    ins = json.dumps([[o.name, f"E{edge_near(o, q)}"] for q in pts])
    return bpy.ops.nproto.edge_fillet(inputs=ins, radius=r)

x, y, z = WD / 2, DP / 2, HT / 2
r1 = fillet(B, [(0, -y, z)], 2 * IN)
# the right end: the first fillet's end arc, what is left of the vertical edge and of the top edge
arc = (x, -y + 2 * IN * (1 - 0.7071), z - 2 * IN * (1 - 0.7071))
r2 = fillet(B, [arc, (x, -y, (-z + z - 2 * IN) / 2), (x, (-y + 2 * IN + y) / 2, z)], IN)
r3 = bpy.ops.nproto.push_pull(faces=json.dumps([[B.name, [-x, 0.0, 0.0]]]), distance=9 * IN)
nf = store.get_brep(B).face_count()
check("box, two fillets and a push as history steps", r1 == r2 == r3 == {'FINISHED'}
      and len(features.stack(B)) == 3 and nf == 10, (r1, r2, r3, nf))
vol0 = abs(store.get_brep(B).volume(1e-6))

def shape(sh):
    """The first fillet's shape set as in its panel and the object rebuilt -> (faces, volume)."""
    raw = json.loads(B[features.PROP_STACK])
    raw[0]["params"]["shape"] = sh
    B[features.PROP_STACK] = json.dumps(raw)
    features.rebuild(B, ctx, force=True)
    b = store.get_brep(B)
    return b.face_count(), abs(b.volume(1e-6))

blend_ref = shape("BLEND")          # what the Blend gives before the origin moves
shape("CIRCULAR")
loc0 = B.location.copy()

bpy.ops.object.select_all(action='DESELECT')
B.select_set(True); ctx.view_layer.objects.active = B
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
ctx.view_layer.update()
shift = (B.location - loc0).length
st = features.stack(B)

def on_input(k):
    """How far step k's stored edge points lie from edges of what it is applied to."""
    st = features.stack(B)
    text = features.base_text(B)
    for e in st[:k]:
        text = steps.APPLY[e["op"]](B, text, e["inputs"], e["params"])
    M = mids_of_text(text)
    return max(float(np.min(np.linalg.norm(M - np.array(q), axis=1))) for q in st[k]["params"]["mids_local"])

def mids_of_text(text):
    out = []
    for e in store.brep_from_text(text).edges():
        m = W._edge_mid(e)
        out.append(np.array(m) if m is not None else np.full(3, np.inf))
    return np.array(out)

d1 = on_input(1)
check("set origin: the second fillet's edge points moved with the B-rep (still on its edges)",
      shift > 0.1 and d1 < 1e-6, (shift, d1))
check("set origin: the push's face point moved too",
      abs(st[2]["params"]["faces_local"][0][0] - (-x - (B.location.x - loc0.x))) < 1e-6,
      st[2]["params"]["faces_local"])
features.rebuild(B, ctx, force=True)
check("set origin: a rebuild gives the same solid",
      store.get_brep(B).face_count() == nf and abs(abs(store.get_brep(B).volume(1e-6)) - vol0) < 1e-6 * vol0)

# the first fillet a Blend: the second keeps its three edges (the same solid as before Set Origin)
nb, vb = shape("BLEND")
check("first fillet made a Blend after Set Origin: the second fillet keeps its edges",
      nb == blend_ref[0] and abs(vb - blend_ref[1]) < 1e-6 * vb and on_input(1) < 0.01, (nb, vb, blend_ref, on_input(1)))

# what a step made (its faces lit while it is open) moves with its stored points and keeps its key
from mathutils import Vector
bpy.ops.nproto.add_primitive(kind="BOX", width=0.2, depth=0.2, height=0.2)
S = ctx.active_object
bpy.ops.nproto.shell(faces=json.dumps([[S.name, [0.0, 0.0, 0.1]]]), thickness=0.01)
e0 = features.stack(S)[0]
made0 = steps.made_of(S, e0["op"], e0["params"])
ctx.scene.cursor.location = S.matrix_world @ Vector((0.05, 0.0, 0.0))
bpy.ops.object.select_all(action='DESELECT')
S.select_set(True); ctx.view_layer.objects.active = S
bpy.ops.object.origin_set(type='ORIGIN_CURSOR')
e1 = features.stack(S)[0]
made1 = steps.made_of(S, e1["op"], e1["params"])
moved = bool(made0 and made1 and made0["faces"] and len(made1["faces"]) == len(made0["faces"]) and all(
    np.allclose(np.array(a) - np.array(b), (-0.05, 0.0, 0.0), atol=1e-9) for a, b in zip(made1["faces"], made0["faces"])))
features.rebuild(S, ctx, force=True)
made2 = steps.made_of(S, e1["op"], e1["params"])
check("set origin: a Shell step's lit faces moved with it (as a rebuild stores them)",
      moved and made2 and len(made2["faces"]) == len(made1["faces"]) and all(
          min(np.linalg.norm(np.array(a) - np.array(b)) for b in made1["faces"]) < 1e-6 for a in made2["faces"]),
      (made0, made1, made2))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
