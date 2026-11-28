"""Least-squares knot placement is symmetric, so fits of mirror-symmetric
rows (a fitted Boundary on a symmetric loop) come out symmetric:
    blender -b --factory-startup --python tests/test_ls_knots.py"""
import json, math, os, sys
import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import geom, store, sweeps
from blender_nurbs.kernel import load as _kl
ext = _kl().blender_ext

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

ctx = bpy.context

# 1. knots of symmetric parameters are symmetric, for every count the fits use
worst = 0.0
empty = []
for N in (6, 12, 24, 48, 61):
    for prm in (np.linspace(0, 1, N), 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, N))):
        for p in (1, 2, 3, 5):
            if p >= N:
                continue
            for n_cvs in range(p + 1, N + 1):
                U = np.array(geom._ls_knots(prm, n_cvs, p))
                worst = max(worst, float(np.abs(U + U[::-1] - 1.0).max()))
                # near interpolation a span can fall between two samples (fit_rows
                # skips that count); the book's formula did so from 0.52 N
                if np.any(np.diff(U) < -1e-15) or (n_cvs <= 0.6 * N and geom._empty_span(prm, U)):
                    empty.append((N, p, n_cvs))
check("ls knots: symmetric parameters -> knots symmetric about 1/2", worst < 1e-12, f"worst {worst:.1e}")
check("ls knots: non-decreasing, a sample in every span up to 0.6 x samples CVs", not empty, str(empty[:5]))
U = geom._ls_knots(np.linspace(0, 1, 24), 13, 3)
check("ls knots: 24 samples, 13 CVs -> middle knot at 0.5 (was 0.478)", abs(U[8] - 0.5) < 1e-12, f"{U[8]:.4f}")


# 2. a fitted Boundary on a loop mirrored in x has a mirrored CV net
def nurbs(name, pts, order=4):
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1)
    for q, c in zip(sp.points, pts): q.co = (*c, 1.0)
    sp.order_u = order; sp.use_endpoint_u = True
    o = bpy.data.objects.new(name, cu); ctx.collection.objects.link(o); return o

# a dust-pan like loop: an arch on top, a dip at the bottom, straight sides
xs = np.linspace(-1.0, 1.0, 9)
top = nurbs("top", [(x, 2.0 + 0.8 * math.cos(0.5 * math.pi * x), 0.3 * x * x) for x in xs])
bot = nurbs("bot", [(x, 0.5 * (1 - x * x) ** 2, 0.0) for x in xs])
lft = nurbs("lft", [(-1.0, 0.0, 0.0), (-1.0, 2.0, 0.3)], order=2)
rgt = nurbs("rgt", [(1.0, 0.0, 0.0), (1.0, 2.0, 0.3)], order=2)
r = bpy.ops.nproto.boundary(inputs=json.dumps([[o.name, "S0"] for o in (bot, rgt, top, lft)]),
                            bd_method="FIT", samples=24)
o = ctx.active_object
d = ext.surface_cvs(store.get_surfaces(o)[0])
nu, nv = d["count_u"], d["count_v"]
S = np.array(d["points"], float).reshape(nu, nv, -1)[..., :3]
ku = np.array(d["knots_u"], float)
mirror_u = S[::-1].copy(); mirror_u[..., 0] *= -1        # x -> -x reverses the bottom / top rows (u)
dev = float(np.abs(mirror_u - S).max())
check("fitted boundary on a mirrored loop: knots along the mirrored rows symmetric",
      r == {'FINISHED'} and not sweeps.boundary_info["exact"] and np.abs(ku + ku[::-1] - (ku[0] + ku[-1])).max() < 1e-9,
      f"{nu}x{nv} CVs, knots u {np.round(ku, 3).tolist()}")
check("fitted boundary on a mirrored loop: CV net mirrored", dev < 1e-9, f"max deviation {dev:.1e}")

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
