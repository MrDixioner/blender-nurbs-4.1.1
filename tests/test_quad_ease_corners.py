"""Ease Corners (Loft with rails / Patch Quad Sided) eases a G2 profile's
curvature toward a corner only where the other side cannot hold G2 with it:
at a corner whose other side holds G2 too and agrees (both on one surface)
easing just one side made their rows fight (a wavy net):
    blender -b --factory-startup --python tests/test_quad_ease_corners.py"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import square

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

R, A, M = 2.0, 0.4, 41


def on_sphere(a, b):
    v = np.array([a, b, 1.0])
    return R * v / np.linalg.norm(v)


def side(fixed, along_u):
    """A side on the sphere: its neighbour is the sphere itself (normal, form)."""
    s = np.linspace(-A, A, M)
    P = np.array([on_sphere(x, fixed) if along_u else on_sphere(fixed, x) for x in s])
    N = P / R
    T = np.gradient(P, axis=0)
    B = np.cross(T, N)
    B /= np.linalg.norm(B, axis=1)[:, None]
    sd = square.Side(P, B, N, np.full(M, -1.0 / R))
    sd.Q = np.array([-(np.eye(3) - np.outer(n, n)) / R for n in N])
    return sd


def fades(ks, ease=0.2):
    sides = [side(-A, True), side(A, False), side(A, True), side(-A, False)]   # bottom, right, top, left
    square.EASE_G2.clear()
    square.EASE_G2.update({0: ease, 2: ease})
    try:
        conflicts = square.corner_fades(sides, ks)
    finally:
        square.EASE_G2.clear()
    return sides, conflicts


sides, conf = fades([2, 2, 2, 2])
check("one surface all round: no corner conflicts", not conf, str(conf))
check("G2 rails on the same surface: the profiles are not eased at any corner",
      all(np.allclose(sides[i].fade2, 1.0) for i in (0, 2)),
      f"min fade {min(sides[i].fade2.min() for i in (0, 2)):.3f}")

sides, conf = fades([2, 1, 2, 2])
b, t = sides[0].fade2, sides[2].fade2
check("a G1 rail (right): the profiles ease toward it", b[-1] < 1e-9 and t[-1] < 1e-9, f"{b[-1]:.3f} {t[-1]:.3f}")
check("... and still not toward the G2 rail on the same surface (left)", np.allclose(b[: M // 2], 1.0) and
      np.allclose(t[: M // 2], 1.0), f"{b[0]:.3f} {t[0]:.3f}")

sides, conf = fades([2, 0, 2, 0])
check("G0 rails: eased toward every corner, as before",
      all(sides[i].fade2[0] < 1e-9 and sides[i].fade2[-1] < 1e-9 for i in (0, 2)))

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
