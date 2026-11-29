"""Refit to Trim: turn a trimmed, four-sided face into an untrimmed NURBS
surface whose four edges ARE the trim boundary and whose shape follows the
original surface (Alias "untrim to boundary" / Rhino-style rebuild-to-edges).

The outer trim loop is split into 4 sides at its corners and each side is
mapped back into the surface's own parameters (u, v).

* Exact: when the four sides run along isoparms of the surface (a fillet or
  blend cut across its ends), the trim is a rectangle in (u, v) and the
  result is the surface cut there by knot insertion: no deviation, the
  original degrees and CV layout, and its continuity with neighbours kept.
* Fit: otherwise a Coons patch spans the four sides in (u, v), each side
  sampled evenly in (u, v) (not in 3D length: arc length is not a spline in
  the surface's parameter, and fitting it costs many spans for nothing). The
  surface is evaluated through it and fitted with a clean net (degree per
  direction, auto spans to a tolerance, adaptive knots), holding G0/G1/G2
  with the original surface along each side (merge.refit_net).

The refit's U runs along the original's u (V along v), in the same sense, so
degrees map across and the normal keeps its side. Only the four-sided outer
loop is used (no holes).
"""

import numpy as np

from . import geom, store


def _k():
    from .kernel import load
    m = load()
    return m, m.blender_ext


CORNER_DEG = 25.0


def _edge_polyline(edge, n=64):
    t0, t1 = edge.parameter_range()
    return np.array([_point_at(edge, t, t0, t1) for t in np.linspace(t0, t1, n)], float)


def _point_at(edge, t, t0, t1):
    """edge.point_at(t), stepping a hair inside the range if the kernel calls
    an end parameter out of range (its float rounding differs between the
    Windows / Linux / macOS builds)."""
    try:
        return edge.point_at(t)
    except Exception:
        h = (t1 - t0) or 1.0
        for k in (1e-12, 1e-10, 1e-8):
            try:
                return edge.point_at(min(max(t, t0 + k * h), t1 - k * h))
            except Exception:
                continue
        raise


def _chain(polys, tol):
    """Chain edge polylines into one closed loop (orienting them)."""
    loop = [polys[0]]
    rest = list(range(1, len(polys)))
    while rest:
        end = loop[-1][-1]
        k = min(rest, key=lambda i: min(np.linalg.norm(polys[i][0] - end), np.linalg.norm(polys[i][-1] - end)))
        p = polys[k]
        if np.linalg.norm(p[0] - end) > np.linalg.norm(p[-1] - end):
            p = p[::-1]
        if np.linalg.norm(p[0] - end) > tol:
            raise RuntimeError("the trim boundary is not one closed loop")
        loop.append(p)
        rest.remove(k)
    return loop


def _four_sides(loop):
    """Split a chained loop of edge polylines into 4 sides at its corners."""
    n = len(loop)
    turn = []
    for i in range(n):
        a = loop[i - 1][-1] - loop[i - 1][-4]
        b = loop[i][3] - loop[i][0]
        c = float(a @ b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0)
        turn.append(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))
    if n == 4:
        starts = [0, 1, 2, 3]
    else:
        starts = sorted(range(n), key=lambda i: -turn[i])[:4]
        if len(starts) < 4 or min(turn[i] for i in starts) < CORNER_DEG:
            raise RuntimeError(f"the trim boundary has {sum(t >= CORNER_DEG for t in turn)} corners -- "
                               "Refit to Trim needs a four-sided boundary")
        starts.sort()
    sides = []
    for j in range(4):
        a, b = starts[j], starts[(j + 1) % 4]
        idx = list(range(a, b)) if a < b else list(range(a, n)) + list(range(0, b))
        sides.append(np.vstack([loop[i] if k == 0 else loop[i][1:] for k, i in enumerate(idx)]))
    return sides


def _resample(P, m):
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, d[-1], m)
    return np.array([np.interp(t, d, P[:, k]) for k in range(3)]).T


def boundary_uv(surf, sides, m):
    """3D samples of the 4 sides (bottom, right, top, left; bottom/top along +s,
    left/right along +t) and their UV images on the surface."""
    from .square import _foot
    s0, s1, s2, s3 = sides
    oriented = [s0, s1, s2[::-1], s3[::-1]]
    P3, UV = [], []
    prev = None
    for side in oriented:
        Q = _resample(side, m)
        uv = []
        for q in Q:
            prev = _foot(surf, q, prev)
            uv.append(prev)
        P3.append(Q)
        UV.append(np.array(uv))
    (u0, u1), (v0, v1) = surf.u_domain(), surf.v_domain()
    for uv in UV:
        d = np.abs(np.diff(uv, axis=0))
        if (d[:, 0] > 0.5 * (u1 - u0)).any() or (d[:, 1] > 0.5 * (v1 - v0)).any():
            raise RuntimeError("the trim boundary crosses the surface seam")
    return P3, UV


ISO_TOL = 1e-6           # a side whose u (or v) varies less than this (normalized) runs along an isoparm
DEFAULT_TOL_REL = 1e-4
MAX_AUTO_DEGREE = 7


def _subpatch_dir(P, U, p, a, b):
    """CVs (along axis 0) and knots of the curves P restricted to [a, b]
    (knots inserted to multiplicity p at a and b; exact, rational too)."""
    U = [float(x) for x in U]
    Pw = [P[i] for i in range(len(P))]
    eps = 1e-9 * (U[-1] - U[0])
    snap = lambda t: next((x for x in U if abs(x - t) <= 1e-7 * (U[-1] - U[0])), t)
    a, b = snap(a), snap(b)
    for t in (a, b):
        if U[0] + eps < t < U[-1] - eps:
            while sum(abs(x - t) <= 1e-12 for x in U) < p:
                Pw, U = geom._insert_knot(Pw, U, p, t)
    la = max(i for i, x in enumerate(U) if abs(x - a) <= 1e-12)
    fb = min(i for i, x in enumerate(U) if abs(x - b) <= 1e-12)
    knots = [a] * (p + 1) + U[la + 1:fb] + [b] * (p + 1)
    n = len(knots) - p - 1
    i0 = la - p
    return np.array(Pw[i0:i0 + n]), knots


def subpatch(net, ua, ub, va, vb):
    """The net cut to [ua, ub] x [va, vb] (its own normalized parameters),
    knots back on 0..1."""
    from .merge import _norm_knots
    P, Uu = _subpatch_dir(net["P"], net["Uu"], net["pu"], ua, ub)
    Q, Uv = _subpatch_dir(P.transpose(1, 0, 2), net["Uv"], net["pv"], va, vb)
    return {"P": Q.transpose(1, 0, 2), "Uu": _norm_knots(Uu), "Uv": _norm_knots(Uv),
            "pu": net["pu"], "pv": net["pv"]}


def _orient_sides(sides, F):
    """Order and direction of the 4 sides so that the bottom runs along +u
    and the left along +v of the surface. F: each side's normalized (u, v)
    samples in its own direction. Returns (sides, [B, R, T, L] (u, v)
    samples, B/T along +s and L/R along +t)."""
    best = None
    for j in range(4):
        for rev in (False, True):
            if rev:
                idx = [(j - k) % 4 for k in range(4)]
                S = [sides[i][::-1] for i in idx]
                f = [F[i][::-1] for i in idx]
            else:
                idx = [(j + k) % 4 for k in range(4)]
                S = [sides[i] for i in idx]
                f = [F[i] for i in idx]
            B, R, T, L = f[0], f[1], f[2][::-1], f[3][::-1]
            score = (B[-1, 0] - B[0, 0]) + (L[-1, 1] - L[0, 1])
            if best is None or score > best[0]:
                best = (score, S, [B, R, T, L])
    return best[1], best[2]


def _iso_rect(UV):
    """(ua, ub, va, vb) when the four sides are isoparms of the surface (a
    rectangle in its parameters: B/T at constant v, L/R at constant u), else
    None."""
    B, R, T, L = UV
    spread = lambda X, k: float(np.ptp(X[:, k]))
    if max(spread(B, 1), spread(T, 1), spread(L, 0), spread(R, 0)) > ISO_TOL:
        return None
    ua, ub = float(np.mean([L[:, 0].mean(), B[0, 0], T[0, 0]])), float(np.mean([R[:, 0].mean(), B[-1, 0], T[-1, 0]]))
    va, vb = float(np.mean([B[:, 1].mean(), L[0, 1], R[0, 1]])), float(np.mean([T[:, 1].mean(), L[-1, 1], R[-1, 1]]))
    if ub - ua < 1e-6 or vb - va < 1e-6:
        return None
    return ua, ub, va, vb


def _ref_net(G, p=5):
    """Smooth dense least-squares net through an (m x m) grid at even
    parameters: derivatives of the sampled map (for the edge holds)."""
    m = G.shape[0]
    t = np.linspace(0, 1, m)
    n = min(m, m // 2 + p)
    U = np.asarray(geom.clamped_uniform_knots(n, p), float)
    A = geom.interp_matrix(t, U, p, n)
    Xv = np.linalg.lstsq(A, G.transpose(1, 0, 2).reshape(m, -1), rcond=None)[0]       # (n, m*3): along v per u
    Xv = Xv.reshape(n, m, 3).transpose(1, 0, 2).reshape(m, -1)                           # (m, n*3)
    X = np.linalg.lstsq(A, Xv, rcond=None)[0].reshape(n, n, 3)
    H = np.concatenate([X, np.ones((n, n, 1))], axis=2)
    return {"P": H, "Uu": U, "Uv": U, "pu": p, "pv": p}


def refit_text(text, degree_u=0, degree_v=0, spans_u=0, spans_v=0, tol=0.0, cont="G1", method="AUTO",
               tol_rel=DEFAULT_TOL_REL, samples=81, degree=None):
    """Brep text of the untrimmed refit. Returns (text, info).
    degree_u / degree_v: 0 = the original's degree that way (at least 3);
    spans 0 = auto; tol: absolute (0 = tol_rel x size); cont: FREE/G0/G1/G2
    for every side or per side {u0, u1, v0, v1} (Fit only); method: AUTO
    (exact when the trim runs along isoparms) or FIT. degree: one degree for
    both directions (older callers)."""
    from . import merge
    _, ext = _k()
    if degree is not None:
        degree_u = degree_v = int(degree)
    brep = store.brep_from_text(text)
    if brep.face_count() != 1:
        raise RuntimeError("Refit to Trim works on single trimmed surfaces")
    face = brep.faces()[0]
    surf = face.surface()
    net = merge._face_net(ext, surf)
    d = ext.surface_cvs(surf)
    ku, kv = d["knots_u"], d["knots_v"]
    norm = lambda uv: np.c_[(uv[:, 0] - ku[0]) / ((ku[-1] - ku[0]) or 1.0),
                            (uv[:, 1] - kv[0]) / ((kv[-1] - kv[0]) or 1.0)]
    polys = [_edge_polyline(e) for e in face.edges()]
    allp = np.vstack(polys)
    size = float(np.linalg.norm(np.ptp(allp, axis=0))) or 1.0
    tol = float(tol) if tol and tol > 0 else tol_rel * size
    loop = _chain(polys, 1e-3 * size)
    sides = _four_sides(loop)
    m = int(samples)
    _, UVo = boundary_uv(surf, sides, 2 * m - 1)          # B, R, T (reversed), L (reversed) of the corner split
    F = [norm(UVo[0]), norm(UVo[1]), norm(UVo[2])[::-1], norm(UVo[3])[::-1]]
    sides, UV = _orient_sides(sides, F)
    info = {"size": size, "tolerance": tol}
    rect = _iso_rect(UV) if method != "FIT" else None
    if rect is not None:
        out = subpatch(net, *rect)
        dev = 0.0
        info.update(method="EXACT", edges_ok=True)
    else:
        UVr = [merge._resample_uv(X, m) for X in UV]
        C = merge._coons(*UVr).reshape(-1, 2).clip(0.0, 1.0)
        G = merge._eval_pts(net, C[:, 0], C[:, 1])[0].reshape(m, m, 3)
        R = _ref_net(G)
        memo = {}

        def ref(a, b, du=0, dv=0):            # the fit asks the same rows again on every try: keep them
            a, b = np.asarray(a, float), np.asarray(b, float)
            key = (a.tobytes(), b.tobytes(), du, dv)
            if key not in memo:
                memo[key] = merge.eval_d(R, a, b, du, dv)
            return memo[key]
        pu = int(degree_u) or min(MAX_AUTO_DEGREE, max(3, net["pu"]))
        pv = int(degree_v) or min(MAX_AUTO_DEGREE, max(3, net["pv"]))
        c = merge._cont_dict(cont)
        edge_tol = tol                 # the edge may sit as far off the trim as the surface off the original
        t = np.linspace(0, 1, m)
        surf_err = lambda nt: float(np.linalg.norm(merge.eval_net(nt, t, t) - G, axis=2).max())
        out, _, dev, errs = merge.refit_net(ref, (pu, pv), spans_u, spans_v, tol, c, edge_tol, m=m,
                                            surf_err=surf_err, kmin=1.0 / size)
        dev = max(dev, merge._deviation_to_faces(out, [face], 17))
        info.update(method="FIT", continuity=c, edge_tolerance=edge_tol, edges=errs,
                    edge_worst=merge._worst(errs), edges_ok=merge.edges_ok(errs, edge_tol))
    P, nu, nv = out["P"], out["P"].shape[0], out["P"].shape[1]
    X = merge._xyz(P)
    W = P[..., 3]
    pts = [tuple(map(float, X[i, j])) for i in range(nu) for j in range(nv)]
    wts = None if np.allclose(W, 1.0) else [float(W[i, j]) for i in range(nu) for j in range(nv)]
    s = ext.surface_from_cvs(int(out["pu"]), int(out["pv"]), pts, [float(k) for k in out["Uu"]],
                             [float(k) for k in out["Uv"]], wts)
    spans = tuple(len(set(np.round(np.asarray(U, float), 12))) - 1 for U in (out["Uu"], out["Uv"]))
    info.update({"cvs": (nu, nv), "spans": spans, "degree": (int(out["pu"]), int(out["pv"])),
                 "deviation": float(dev)})
    return store.brep_to_text(ext.brep_from_surface(s)), info


LAST_INFO = {}


CONT_KEYS = {s_: f"refit_cont_{s_}" for s_ in ("u0", "u1", "v0", "v1")}


def params_args(p):
    """refit_text keyword arguments from a history step's params (older steps
    have one refit_degree for both directions)."""
    old = int(p.get("refit_degree", 0) or 0)
    return {"degree_u": int(p.get("refit_degree_u", old)), "degree_v": int(p.get("refit_degree_v", old)),
            "spans_u": int(p.get("refit_spans_u", 0)), "spans_v": int(p.get("refit_spans_v", 0)),
            "tol": float(p.get("refit_tolerance", 0.0)), "method": p.get("refit_method", "AUTO"),
            "cont": {s_: p.get(k, "G1") for s_, k in CONT_KEYS.items()}}


def apply_refit_trim(obj, text, inputs, p):
    out, info = refit_text(text, **params_args(p))
    LAST_INFO.clear()
    LAST_INFO.update(info)
    return out


def _label(p):
    a = params_args(p)
    deg = lambda x: x or "auto"
    head = "Refit to Trim · " + ("exact on isoparms, else " if a["method"] != "FIT" else "")
    return (head + f"degree {deg(a['degree_u'])} x {deg(a['degree_v'])}, spans "
            f"{a['spans_u'] or 'auto'} x {a['spans_v'] or 'auto'}")


def _register_step():
    from . import steps
    steps.APPLY["refit_trim"] = apply_refit_trim
    steps.LABEL["refit_trim"] = _label


_register_step()
