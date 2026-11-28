"""Shell: a closed solid hollowed into walls, the picked faces taken away:
    blender -b --factory-startup --python tests/test_shell.py"""
import json, math, os, sys, time
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, store, subsel, shell, steps
from blender_nurbs.pushpull import face_frame

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)

def poly(name, pts, cyclic=True):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts): p.co = (*c, 1.0)
    sp.use_cyclic_u = cyclic
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o); return o

def ins(*pairs): return json.dumps([[o.name, r] for o, r in pairs])
def vol(o): return abs(store.get_brep(o).volume(1e-6))
def solid(o): return bool(store.get_brep(o).is_manifold_solid())
def faces(*items): return json.dumps([[o.name, list(p)] for o, p in items])
def nfaces(o): return store.get_brep(o).face_count()

def step_hl(o, k):
    """Faces the history panel outlines in blue with step k of o picked."""
    from blender_nurbs import subsel as _ss
    ctx.view_layer.objects.active = o
    bpy.ops.nproto.tree_step(name=o.name, root=o.name, index=k)
    out = sorted(_ss.step_faces(o))
    o.nproto_step.focus = False
    return out

def near_face(o, q):
    fs = store.get_brep(o).faces()
    return min(range(len(fs)), key=lambda j: fs[j].closest_point(tuple(map(float, q)))[1])

def face_info(o, js):
    fs = store.get_brep(o).faces()
    return [(j, [round(float(x), 3) for x in fs[j].centroid()], round(fs[j].area(), 3)) for j in js]

def run(op, *a, **kw):
    try:
        return op(*a, **kw)
    except RuntimeError as exc:
        print("   ", exc)
        return {'CANCELLED'}

def extruded(pts, h, name="R"):
    R = poly(name, pts)
    bpy.ops.nproto.extrude(inputs=ins((R, "S0")), distance=h, direction="Z", body="NEW")
    return ctx.active_object

def select(*objs):
    for o in ctx.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    ctx.view_layer.objects.active = objs[-1]

def preview_on_result(o, removed_idx, before_text, t, side="INSIDE"):
    """How far the preview's inner edges (wall_edges on the body before) lie
    from the shelled body: the preview shows the cavity where it will be."""
    after_text = o[store.PROP_BREP]
    store.set_geometry_text(o, before_text, ctx, keep_untrimmed=False)
    walls = shell.wall_edges(o, removed_idx)
    store.set_geometry_text(o, after_text, ctx, keep_untrimmed=False)
    b = store.get_brep(o)
    Mi = np.array(o.matrix_world.inverted())
    s = t if side == "OUTSIDE" else -t
    V = np.array([v.point() for v in b.vertices()], float)
    worst = 0.0
    for P, D, rim in walls:
        Q = P + s * D
        for q in Q:
            ql = (Mi @ np.r_[q, 1.0])[:3]
            worst = max(worst, min(f.closest_point(tuple(map(float, ql)))[1] for f in b.faces()))
        for q in (Q[0], Q[-1]):        # the ends are corners of the result
            ql = (Mi @ np.r_[q, 1.0])[:3]
            worst = max(worst, float(np.min(np.linalg.norm(V - ql, axis=1))))
    return worst

for hist in (True, False):
    ctx.scene.nproto_settings.construction_history = hist
    tag = "history" if hist else "no history"

    # a block, its top taken away: an open box
    clear()
    B = extruded([(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)], 2)
    before = B[store.PROP_BREP]
    top = [i for i in range(nfaces(B)) if face_frame(B, i)[1][2] > 1.999]
    t0 = time.perf_counter()
    r = run(bpy.ops.nproto.shell, faces=faces((B, (2, 1.5, 2))), thickness=0.2)
    dt = time.perf_counter() - t0
    want = 24 - 3.6 * 2.6 * 1.8
    check(f"[{tag}] box: top open, walls 0.2 inside", r == {'FINISHED'} and solid(B) and abs(vol(B) - want) < 1e-5
          and nfaces(B) == 11, f"vol {vol(B):.5f} want {want:.5f} faces {nfaces(B)} {dt * 1000:.0f} ms")
    if r == {'FINISHED'}:
        d = preview_on_result(B, top, before, 0.2)
        check(f"[{tag}] box: the preview's inner edges and corners lie on the result", d < 1e-6, f"{d:.2e}")
    if hist:
        st = features.stack(B)
        check("history: one shell step", len(st) == 1 and st[0]["op"] == "shell"
              and steps.LABEL["shell"](st[0]["params"]) == "Shell · 0.2 m · 1 face open", str(st))
        outer = {near_face(B, q) for q in ((2, 1.5, 0), (2, 0, 1), (2, 3, 1), (0, 1.5, 1), (4, 1.5, 1))}
        want = sorted(set(range(nfaces(B))) - outer)
        hl = step_hl(B, 0)
        check("history: picked Shell step highlights the inner walls and the rim", hl == want and len(want) == 6,
              f"{face_info(B, hl)} want {want}")
        # the step's thickness edited: the walls follow
        raw = json.loads(B[features.PROP_STACK]); raw[0]["params"]["thickness"] = 0.5
        B[features.PROP_STACK] = json.dumps(raw)
        features.rebuild(B, ctx, force=True)
        want = 24 - 3.0 * 2.0 * 1.5
        check("history: thickness 0.5 on rebuild", abs(vol(B) - want) < 1e-5, f"vol {vol(B):.5f} want {want:.5f}")
        outer = {near_face(B, q) for q in ((2, 1.5, 0), (2, 0, 1), (2, 3, 1), (0, 1.5, 1), (4, 1.5, 1))}
        hl = step_hl(B, 0)
        check("history: the edited step's highlight follows its new walls (recorded on rebuild)",
              hl == sorted(set(range(nfaces(B))) - outer) and len(hl) == 6
              and len(json.loads(B[steps.PROP_MADE])) == 1, f"{face_info(B, hl)}")
        # the body before the step changed (moved): the step follows
        B.location.x = 10; ctx.view_layer.update()
        features.rebuild(B, ctx, force=True)
        check("history: moved body rebuilds the same shell", abs(vol(B) - want) < 1e-5, f"vol {vol(B):.5f}")

    # an L of a welded frame (one body), both ends taken away: a mitred tube
    clear()
    s, L = 0.5, 5.0
    Lb = extruded([(0, 0, 0), (L, 0, 0), (L, s, 0), (s, s, 0), (s, L, 0), (0, L, 0)], s, "L")
    v0 = vol(Lb)
    before = Lb[store.PROP_BREP]
    ends = [(L, s / 2, s / 2), (s / 2, L, s / 2)]
    idx = [min(range(nfaces(Lb)), key=lambda i: np.linalg.norm(face_frame(Lb, i)[1] - np.array(e))) for e in ends]
    r = run(bpy.ops.nproto.shell, faces=faces(*[(Lb, e) for e in ends]), thickness=0.05)
    cav = (L - 0.05) * 0.4 * 0.4 + (L - 0.45) * 0.4 * 0.4
    check(f"[{tag}] L frame: both ends open, a tube", r == {'FINISHED'} and solid(Lb)
          and abs(vol(Lb) - (v0 - cav)) < 1e-5, f"vol {vol(Lb):.5f} want {v0 - cav:.5f} faces {nfaces(Lb)}")
    if r == {'FINISHED'}:
        d = preview_on_result(Lb, idx, before, 0.05)
        check(f"[{tag}] L frame: the preview's inner edges and corners lie on the result", d < 1e-6, f"{d:.2e}")

    # Face mode picks on two bodies at once (the welded frame's two halves)
    clear()
    A = extruded([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)], 1, "A")
    C = extruded([(5, 0, 0), (7, 0, 0), (7, 1, 0), (5, 1, 0)], 1, "C")
    for o, x in ((A, 2), (C, 5)):
        i = min(range(nfaces(o)), key=lambda k: abs(face_frame(o, k)[1][0] - x) + abs(face_frame(o, k)[1][2] - 0.5))
        subsel.set_picks(o, "FACE", [i])
    select(A, C)
    r = run(bpy.ops.nproto.shell, thickness=0.1)
    want = 2 - 1.9 * 0.8 * 0.8
    check(f"[{tag}] Face mode picks on two bodies", r == {'FINISHED'} and abs(vol(A) - want) < 1e-5
          and abs(vol(C) - want) < 1e-5 and not subsel.picks(A, "FACE"), f"{vol(A):.5f} {vol(C):.5f} want {want:.5f}")

    # walls outside: the body becomes the cavity
    clear()
    B = extruded([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)], 2)
    before = B[store.PROP_BREP]
    top = [i for i in range(nfaces(B)) if face_frame(B, i)[1][2] > 1.999]
    r = run(bpy.ops.nproto.shell, faces=faces((B, (1, 1, 2))), thickness=0.1, side="OUTSIDE")
    want = 2.2 * 2.2 * 2.1 - 8
    check(f"[{tag}] walls outside", r == {'FINISHED'} and abs(vol(B) - want) < 1e-5, f"vol {vol(B):.5f} want {want:.5f}")
    if r == {'FINISHED'}:
        d = preview_on_result(B, top, before, 0.1, "OUTSIDE")
        check(f"[{tag}] outside: the preview's outer edges lie on the result", d < 1e-6, f"{d:.2e}")

    # no face: a closed hollow of the selected solid
    clear()
    B = extruded([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)], 2)
    select(B)
    r = run(bpy.ops.nproto.shell, thickness=0.1)
    check(f"[{tag}] closed hollow", r == {'FINISHED'} and solid(B) and abs(vol(B) - (8 - 1.8 ** 3)) < 1e-5
          and nfaces(B) == 12, f"vol {vol(B):.5f} faces {nfaces(B)}")

    # a round bar, both caps taken away: a pipe
    clear()
    bpy.ops.nproto.add_primitive(kind="CYLINDER", radius=0.5, height=3.0, caps=True)
    P = ctx.active_object
    caps = [face_frame(P, i)[0] for i in range(nfaces(P)) if face_frame(P, i)[3]]
    v0 = vol(P)
    r = run(bpy.ops.nproto.shell, faces=faces(*[(P, c) for c in caps]), thickness=0.05)
    h = v0 / (math.pi * 0.25)
    want = math.pi * (0.25 - 0.2025) * h
    check(f"[{tag}] cylinder: both caps open, a pipe", r == {'FINISHED'} and len(caps) == 2
          and abs(vol(P) - want) < 1e-4 * want, f"vol {vol(P):.5f} want {want:.5f} caps {len(caps)}")

    # too thick for the part: refused, the body untouched
    clear()
    B = extruded([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)], 2)
    text = B[store.PROP_BREP]
    r = run(bpy.ops.nproto.shell, faces=faces((B, (1, 1, 2))), thickness=1.5)
    check(f"[{tag}] wall thicker than the part: refused, body kept", r == {'CANCELLED'}
          and B[store.PROP_BREP] == text and not features.stack(B), str(r))

    # a box with its front top edge filleted, the top taken away: the kernel's
    # shell can't open a face tangent to a kept one -- our own walls (worker
    # _shell_open_tangent): the fillet's wall ends square at the rim, the
    # other walls run up to the top's plane as the kernel's would
    clear()
    bpy.ops.nproto.add_primitive(kind='BOX', width=4.0, depth=3.0, height=2.0)
    B = ctx.active_object
    es = store.get_brep(B).edges()
    mid = lambda e: np.array(e.point_at(0.5 * sum(e.parameter_range())), float)
    ei = min(range(len(es)), key=lambda k: np.linalg.norm(mid(es[k]) - np.array((0.0, -1.5, 1.0))))
    bpy.ops.nproto.edge_fillet(inputs=json.dumps([[B.name, f"E{ei}"]]), shape="CIRCULAR", radius=0.5)
    B = ctx.active_object
    before = B[store.PROP_BREP]
    top = [i for i in range(nfaces(B)) if face_frame(B, i)[3] and face_frame(B, i)[1][2] > 0.999]
    r = run(bpy.ops.nproto.shell, faces=faces((B, (0.0, 0.25, 1.0))), thickness=0.1)
    want = 4 * (6 - 0.25 + math.pi / 16) - 3.8 * (2.8 * 1.9 - 0.2 + 0.04 * math.pi)
    check(f"[{tag}] filleted box: top open (a tangent rim), walls 0.1 inside", r == {'FINISHED'} and solid(B)
          and abs(vol(B) - want) < 1e-5 and len(top) == 1, f"vol {vol(B):.6f} want {want:.6f} faces {nfaces(B)}")
    if r == {'FINISHED'}:
        d = preview_on_result(B, top, before, 0.1)
        check(f"[{tag}] filleted box: the preview's inner edges and corners lie on the result", d < 1e-6, f"{d:.2e}")
    store.set_geometry_text(B, before, ctx, keep_untrimmed=False)
    if hist:
        features.clear_history(B)
    r = run(bpy.ops.nproto.shell, faces=faces((B, (0.0, 0.25, 1.0))), thickness=0.1, side="OUTSIDE")
    check(f"[{tag}] filleted box, walls outside: refused (a square rim beside the tangent one), body kept",
          r == {'CANCELLED'} and B[store.PROP_BREP] == before, str(r))

    # an open sheet is refused
    clear()
    R = poly("S", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    bpy.ops.nproto.planar(inputs=ins((R, "S0")))
    S = ctx.active_object
    r = run(bpy.ops.nproto.shell, faces=faces((S, (0.5, 0.5, 0))), thickness=0.1)
    check(f"[{tag}] an open sheet is refused", r == {'CANCELLED'}, str(r))

# a removed face nearly tangent to a kept one (a fillet's run-out, here a
# 0.5 deg crease): the rim's slide in the removed face is 1/sin(angle) --
# 115 thicknesses -- so the preview drew walls metres long. Near tangent the
# wall ends square to the kept face instead.
clear()
k = 2.0 * math.tan(math.radians(0.25))         # each half 0.25 deg off: 0.5 deg between them
B = extruded([(0, 0, 0), (4, 0, 0), (4, 1, 0), (2, 1 + k, 0), (0, 1, 0)], 1, "Crease")
gone = min(range(nfaces(B)), key=lambda i: np.linalg.norm(face_frame(B, i)[1] - np.array((3, 1 + k / 2, 0.5))))
kept = min(range(nfaces(B)), key=lambda i: np.linalg.norm(face_frame(B, i)[1] - np.array((1, 1 + k / 2, 0.5))))
walls = shell.wall_edges(B, [gone])
worst = max(float(np.linalg.norm(D, axis=1).max()) for P, D, rim in walls)
crease = [(P, D) for P, D, rim in walls if rim and np.allclose(P[:, :2], (2, 1 + k), atol=1e-9)]
m = np.array(shell.normals_at(B, kept, [face_frame(B, kept)[1]])[0], float)
along = all(np.allclose(D[:, :2], m[:2], atol=1e-6) for P, D in crease)   # z: the caps at its corners
check("near-tangent rim: the preview's moves stay within a box corner's (sqrt 3)",
      worst < math.sqrt(3) + 1e-6 and len(crease) == 1, f"|D| max {worst:.3f} crease rims {len(crease)}")
check("near-tangent rim: the wall ends along the kept face's normal (in the cap planes)", along,
      str([np.round(D, 4).tolist() for P, D in crease]))

# the user's "shell bug.blend": a box with a setback corner blend where three
# fillets meet, the left and bottom faces (sharing an edge) taken away. The
# kernel's offset of the corner blend folds near its edges (slivers, up to the
# wall off; at some thicknesses a speck of a face plugs a hole in it) -- the
# worker rebuilds it on the exact offset. With extended offsets the kernel
# fails at scattered thicknesses (0.014 here): retried without, where the
# offsets meet anyway.
import gzip
clear()
ctx.scene.nproto_settings.construction_history = True
with gzip.open(os.path.join(ROOT, "tests", "data", "shell_corner_blend.sm.gz"), "rt") as f:
    corner_text = f.read()
corner_src = store.brep_from_text(corner_text)
blend = min(corner_src.faces(), key=lambda F: F.closest_point((0.1636, -0.0938, 0.1389))[1])
open_pts = [(-0.01255, -0.11753, 0.07812), (0.08735, -0.11753, 0.0)]       # the left and the bottom face
for t in (0.01200786, 0.011, 0.014):
    clear()
    C = store.new_object_text(ctx, "Corner", corner_text)
    select(C)
    r = run(bpy.ops.nproto.shell, faces=faces(*[(C, p) for p in open_pts]), thickness=t)
    off = 0.0
    if r == {'FINISHED'}:
        for X in store.get_brep(C).faces():
            xs = X.surface()
            if xs.is_planar() or abs(blend.closest_point(tuple(X.interior_point()))[1] - t) > 1e-4 \
                    or any(abs(F.closest_point(tuple(X.interior_point()))[1] - t) < 1e-6
                           for F in corner_src.faces() if F != blend):
                continue
            (a0, a1), (b0, b1) = xs.u_domain(), xs.v_domain()
            for u in np.linspace(a0, a1, 81):
                for v in np.linspace(b0, b1, 81):
                    if X.classify_uv(u, v) != "outside":
                        off = max(off, abs(blend.closest_point(tuple(xs.evaluate(u, v)))[1] - t))
    check(f"corner blend, left + bottom open, walls {t:g}: shelled, the inner corner on the exact offset",
          r == {'FINISHED'} and solid(C) and nfaces(C) == 18 and 0.0 < off < 1e-6,
          f"{r} faces {nfaces(C)} corner off {off:.1e}")

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
