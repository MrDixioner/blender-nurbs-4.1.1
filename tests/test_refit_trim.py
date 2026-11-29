"""Refit to Trim: a trim along isoparms is cut exactly (the blend fillet of
'refit issue.blend': 4 x 6 CVs, degree 3 x 5, no deviation), a fit samples
the surface at its own parameters (one span at 5 x 5 within 1e-6, was
2.2e-3 when sampled by 3D length), a wavy trim keeps G1 / G2 with the
original surface along its edges, and the normal keeps its side:
    blender -b --factory-startup --python tests/test_refit_trim.py"""
import gzip, json, math, os, sys, time
import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import features, geom, refit, store
from blender_nurbs.square import _foot

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def closest_max(src_face, out_text, n=15):
    s = store.brep_from_text(out_text).faces()[0].surface()
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    return max(src_face.closest_point(tuple(s.evaluate(u, v)))[1]
               for u in np.linspace(u0, u1, n) for v in np.linspace(v0, v1, n))


def same_side(src_face, out_text):
    """The refit's normal points the way the original face's does (at the
    refit's centre and its four edge midpoints)."""
    f = store.brep_from_text(out_text).faces()[0]
    s = f.surface()
    (u0, u1), (v0, v1) = s.u_domain(), s.v_domain()
    ssrc = src_face.surface()
    dots = []
    for a, b in ((0.5, 0.5), (0.5, 0.1), (0.5, 0.9), (0.1, 0.5), (0.9, 0.5)):
        u, v = u0 + a * (u1 - u0), v0 + b * (v1 - v0)
        q = np.array(s.evaluate(u, v))
        uv = _foot(ssrc, q)
        dots.append(float(np.dot(np.array(f.normal_at_uv(u, v)), np.array(src_face.normal_at_uv(*uv)))))
    return min(dots) > 0.99, dots


# --- the blend fillet: four sides on isoparms -> exact cut -------------------
with gzip.open(os.path.join(ROOT, "tests", "data", "refit_blend_fillet.sm.gz"), "rt") as fh:
    bf_text = fh.read()
bf = store.brep_from_text(bf_text).faces()[0]
area0 = store.brep_from_text(bf_text).area(1e-6)

out, info = refit.refit_text(bf_text)
side_ok, dots = same_side(bf, out)
check("blend fillet: exact cut, 4 x 6 CVs, degree 3 x 5, one span each way",
      info["method"] == "EXACT" and tuple(info["cvs"]) == (4, 6) and tuple(info["degree"]) == (3, 5)
      and tuple(info["spans"]) == (1, 1) and info["deviation"] == 0.0, info)
d = closest_max(bf, out)
check("blend fillet: exact cut lies on the original face, same area, normal kept",
      d < 1e-9 and abs(store.brep_from_text(out).area(1e-6) - area0) < 1e-7 * area0 and side_ok,
      f"closest {d:.1e} dots {np.round(dots, 4)}")

out, info = refit.refit_text(bf_text, method="FIT", degree_u=5, degree_v=5, spans_u=1, spans_v=1)
d = closest_max(bf, out)
check("blend fillet, Fit 5 x 5 one span: sampled at the surface's parameters, within 1e-6 (was 2.2e-3)",
      info["method"] == "FIT" and tuple(info["cvs"]) == (6, 6) and info["deviation"] < 1e-6 and d < 1e-6
      and same_side(bf, out)[0], f"{info['deviation']:.1e} closest {d:.1e}")

out, info = refit.refit_text(bf_text, method="FIT")
check("blend fillet, Fit auto: the original's degrees 3 x 5, one span (not 10 x 6)",
      tuple(info["cvs"]) == (4, 6) and tuple(info["degree"]) == (3, 5) and info["deviation"] < 1e-6
      and info["edges_ok"], {k: info[k] for k in ("cvs", "degree", "spans", "deviation")})

a = refit.params_args({"refit_degree": 5, "refit_spans_u": 2})
check("older history steps: one refit_degree feeds both directions",
      a["degree_u"] == 5 and a["degree_v"] == 5 and a["spans_u"] == 2 and a["method"] == "AUTO"
      and set(a["cont"].values()) == {"G1"}, a)

# --- the operator with history on --------------------------------------------
ctx.scene.nproto_settings.construction_history = True
o = store.new_object_text(ctx, "RF_Blend", bf_text)
bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); ctx.view_layer.objects.active = o
r = bpy.ops.nproto.refit_trim()
st = features.stack(o)
check("operator: history step, untrimmed exact cut",
      r == {'FINISHED'} and store.is_natural(o) and st and st[-1]["op"] == "refit_trim"
      and refit.LAST_INFO.get("method") == "EXACT" and tuple(refit.LAST_INFO["cvs"]) == (4, 6), refit.LAST_INFO)
o2 = store.new_object_text(ctx, "RF_Blend_Fit", bf_text)
bpy.ops.object.select_all(action='DESELECT'); o2.select_set(True); ctx.view_layer.objects.active = o2
r = bpy.ops.nproto.refit_trim(refit_method="FIT", refit_degree_u=5, refit_degree_v=4, refit_spans_u=2,
                              refit_cont_v0="G2", refit_cont_u1="FREE")
st = features.stack(o2)
pr = st[-1]["params"] if st else {}
check("operator: Fit with degree U/V, spans and per-side edges stored in the step",
      r == {'FINISHED'} and refit.LAST_INFO.get("method") == "FIT" and tuple(refit.LAST_INFO["degree"]) == (5, 4)
      and refit.LAST_INFO["spans"][0] == 2 and pr.get("refit_cont_v0") == "G2" and pr.get("refit_cont_u1") == "FREE"
      and refit.LAST_INFO["continuity"]["u1"] == -1 and refit.LAST_INFO["continuity"]["v0"] == 2
      and refit.LAST_INFO["edges_ok"], {k: refit.LAST_INFO.get(k) for k in ("cvs", "degree", "spans", "deviation")})

# --- a wavy trim on a cylinder wall: Fit, edges held -------------------------
bpy.ops.nproto.add_primitive(kind="ARC", radius=1.0, angle=120.0, degree="0"); rarc = ctx.active_object
rarc.location = (0, 0, -120)
ins = lambda *pairs: json.dumps([[o_.name, k] for o_, k in pairs])
bpy.ops.nproto.extrude(inputs=ins((rarc, "S0")), distance=4.0, direction="Z"); rwall = ctx.active_object
rwall.name = "RF_Wall"
_wpts = [(x, -3.0, -120 + 3.0 + 0.3 * math.sin(3 * x)) for x in np.linspace(-1.6, 1.6, 41)]
_cu = bpy.data.curves.new("RF_Cut", 'CURVE'); _cu.dimensions = '3D'
_sp = _cu.splines.new('NURBS'); _sp.points.add(len(_wpts[::4]) - 1)
for _p, _c in zip(_sp.points, _wpts[::4]):
    _p.co = (*_c, 1.0)
_sp.order_u = 4; _sp.use_endpoint_u = True
rcut = bpy.data.objects.new("RF_Cut", _cu); ctx.collection.objects.link(rcut)
_ws = store.get_surfaces(rwall)[0]
_ref = geom.world_matrix(rwall) @ Vector(_ws.evaluate(sum(_ws.u_domain()) / 2, sum(_ws.v_domain()) / 2))
bpy.ops.object.select_all(action='DESELECT')
r = bpy.ops.nproto.trim(action="KEEP", target="RF_Wall", cutters=ins((rcut, "S0")), ref_point=tuple(_ref),
                        projection="Y", normal=(0, 0, 1), view_dir=(0, 1, 0))
check("wall trimmed along a wavy curve", r == {'FINISHED'} and not store.is_natural(rwall))
w_text = rwall[store.PROP_BREP]
wf = store.brep_from_text(w_text).faces()[0]
for cont, most in (("G1", 16), ("G2", 20)):          # (the old fit by 3D length: 17 x 4, edges free)
    t0 = time.time()
    out, info = refit.refit_text(w_text, cont=cont)
    dt = time.time() - t0
    d = closest_max(wf, out)
    side_ok, dots = same_side(wf, out)
    check(f"wavy trim, edges {cont}: Fit, light net, within tolerance, edges held, normal kept, quick",
          info["method"] == "FIT" and info["edges_ok"] and max(info["cvs"]) <= most and info["cvs"][0] == 4
          and info["deviation"] <= info["tolerance"] and d <= info["tolerance"] and side_ok and dt < 5.0,
          f"{info['cvs']} deg {info['degree']} spans {info['spans']} dev {info['deviation']:.1e} closest {d:.1e} "
          f"edges {info['edge_worst']} {dt:.1f}s")

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
