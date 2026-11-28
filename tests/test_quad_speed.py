"""Quad Sided / Square speedups give the same answers as the code they replaced:
    blender -b --factory-startup --python tests/test_quad_speed.py"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import blender_nurbs
blender_nurbs.register()
from blender_nurbs import loft_rails, square

ok = True
def check(name, cond, extra=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name, extra)
    ok &= bool(cond)

rng = np.random.default_rng(7)


def folds_loop(X):
    """net_folds as it was: one quad at a time."""
    nu, nv = X.shape[:2]
    tiny = 1e-9 * (float(np.ptp(X.reshape(-1, 3), axis=0).max()) or 1.0)
    bad = 0
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = X[i, j], X[i + 1, j], X[i + 1, j + 1], X[i, j + 1]
            if min(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(d - c), np.linalg.norm(a - d)) < tiny:
                continue
            cr = (np.cross(b - a, d - a), np.cross(c - b, a - b), np.cross(d - c, b - c), np.cross(a - d, c - d))
            nq = cr[0] + cr[1] + cr[2] + cr[3]
            ln = np.linalg.norm(nq)
            if ln < 1e-14:
                continue
            bad += sum(1 for v in cr if float(v @ nq) / ln < -0.05 * ln / 4.0)
    return bad


# smooth nets, nets with crossed CVs, a collapsed side (three-sided), a flat line
nets = []
for k in range(40):
    nu, nv = rng.integers(3, 12, size=2)
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    X = np.stack([u, v, 0.3 * np.sin(3 * u) * np.cos(2 * v)], -1)
    X += rng.normal(scale=[0.0, 0.02, 0.15][k % 3], size=X.shape)          # some fold, some don't
    if k % 5 == 0:
        X[:, -1] = X[0, -1]                                                  # one side collapsed to a point
    nets.append(X)
nets.append(np.zeros((4, 4, 3)))
diff = [(folds_loop(X), square.net_folds(X)) for X in nets]
check("net_folds: vectorised count equals the per-quad loop", all(a == b for a, b in diff),
      f"{sum(1 for a, _ in diff if a)} of {len(diff)} nets fold; mismatches {[d for d in diff if d[0] != d[1]][:3]}")


def nearest_loop(side, x):
    P, t = side.P, side.t
    best = (np.inf, 0.0)
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        ab = b - a
        L = float(ab @ ab)
        s = 0.0 if L < 1e-30 else min(1.0, max(0.0, float((x - a) @ ab) / L))
        d = float(np.linalg.norm(a + s * ab - x))
        if d < best[0]:
            best = (d, t[i] + s * (t[i + 1] - t[i]))
    return best[1], best[0]


class _Side:
    def __init__(self, P):
        self.P = P
        self.t = np.linspace(0, 1, len(P))


worst = 0.0
for k in range(60):
    P = np.cumsum(rng.normal(size=(rng.integers(2, 40), 3)), axis=0)
    if k % 4 == 0 and len(P) > 3:
        P[2] = P[1]                                                          # a zero-length segment
    sd = _Side(P)
    for x in rng.normal(scale=3.0, size=(5, 3)):
        (t0, d0), (t1, d1) = nearest_loop(sd, x), loft_rails._nearest_t(sd, x)
        worst = max(worst, abs(t0 - t1), abs(d0 - d1))
check("_nearest_t: vectorised nearest point equals the segment loop", worst < 1e-12, f"worst {worst:.1e}")

worst = 0.0
for m, n in ((40, 12), (300, 120), (700, 600)):
    M = rng.normal(size=(m, n)) * np.logspace(0, 4, n)                       # columns scaled 1 .. 1e4
    v = rng.normal(size=m)
    y0 = np.linalg.lstsq(M, v, rcond=None)[0]
    y1 = square._lsq_full_rank(M, v)
    worst = max(worst, float(np.abs(y1 - y0).max() / np.abs(y0).max()))
check("_lsq_full_rank: QR + solve equals lstsq on full-rank systems", worst < 1e-9, f"worst relative {worst:.1e}")

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
