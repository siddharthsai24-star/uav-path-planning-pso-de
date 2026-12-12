"""Autonomous UAV Mission Planning (Spline + Wind Energy + Radar No-Fly Zones): PSO vs DE."""
import time
import numpy as np

L = 100.0
START = np.array([5.0, 50.0])
GOAL = np.array([95.0, 50.0])
K = 8                               # control waypoints
D = 2 * K
POP, ITERS, RUNS = 40, 200, 30
SAFETY_MARGIN = 1.2                 # clearance buffer (m)
SPLINE_SUBDIV = 5                   # Catmull-Rom samples per control segment

# Circular radar/no-fly zones: (cx, cy, radius)
OBSTACLES = np.array([
    [25.0, 52.0, 11.5],
    [24.0, 15.0, 11.0],
    [24.0, 86.0, 11.0],
    [48.0, 29.0, 11.5],
    [48.0, 72.0, 11.5],
    [69.0, 51.0, 11.5],
    [74.0, 15.0, 11.0],
    [74.0, 86.0, 11.0],
], dtype=float)
OBS_C = OBSTACLES[:, :2]
OBS_R = OBSTACLES[:, 2] + SAFETY_MARGIN

# Chord baseline waypoints
_T = np.linspace(0.0, 1.0, K + 2)[1:-1, None]
CHORD_BASE = (START[None, :] + _T * (GOAL - START)[None, :]).ravel()


def wind_vector(xy):
    """Spatially varying wind field (m/s) across airspace; shape (..., 2)."""
    x = xy[..., 0]
    y = xy[..., 1]
    wx = 2.5 * np.cos(0.04 * y) + 1.2 * np.sin(0.05 * x)
    wy = 2.8 * np.sin(0.055 * x) * np.cos(0.03 * y)
    return np.stack([wx, wy], axis=-1)


def catmull_rom_path(sol, subdiv=SPLINE_SUBDIV):
    """Interpolate control waypoints into smooth Catmull-Rom spline polyline."""
    ctrl = np.empty((K + 2, 2), dtype=float)
    ctrl[0] = START
    ctrl[1:-1] = sol.reshape(K, 2)
    ctrl[-1] = GOAL

    # Pad endpoints by reflection for smooth boundary tangents
    padded = np.vstack([2 * ctrl[0] - ctrl[1], ctrl, 2 * ctrl[-1] - ctrl[-2]])
    ts = np.linspace(0.0, 1.0, subdiv, endpoint=False)[:, None]
    t2 = ts * ts
    t3 = t2 * ts

    pts = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        seg_pts = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * ts
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        pts.append(seg_pts)
    pts.append(ctrl[-1][None, :])
    return np.clip(np.vstack(pts), 0.0, L)


def init_population(rng):
    X = CHORD_BASE[None, :] + rng.normal(0.0, 20.0, (POP, D))
    return np.clip(X, 2.0, L - 2.0)


def path_metrics(sol):
    """Compute (cost, length, energy, turn_pen, min_clearance, feasible)."""
    pts = catmull_rom_path(sol)
    seg = pts[1:] - pts[:-1]                    # (S, 2)
    seg_len2 = np.sum(seg * seg, axis=1)
    seg_len = np.sqrt(seg_len2)
    total_len = float(np.sum(seg_len))

    # Wind-adjusted aerodynamic energy cost (cruise airspeed V_air = 12 m/s)
    mids = 0.5 * (pts[:-1] + pts[1:])
    w = wind_vector(mids)
    u = seg / np.maximum(seg_len[:, None], 1e-9)
    tailwind = np.sum(u * w, axis=1)
    ground_speed = np.maximum(12.0 + tailwind, 4.0)
    flight_time = seg_len / ground_speed
    energy = float(np.sum(flight_time * 12.0))  # effective air-distance / battery index

    # Smoothness / curvature penalty
    cos_ang = np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0)
    turn_pen = float(np.sum(1.0 - cos_ang))

    # Exact segment-to-circle clearance across all spline segments
    A = pts[:-1, None, :]
    AB = seg[:, None, :]
    AC = OBS_C[None, :, :] - A
    denom = np.maximum(seg_len2[:, None], 1e-12)
    t = np.clip(np.sum(AC * AB, axis=2) / denom, 0.0, 1.0)
    closest = A + t[:, :, None] * AB
    dist = np.linalg.norm(OBS_C[None, :, :] - closest, axis=2)
    min_clr = float(np.min(dist - OBSTACLES[None, :, 2]))

    pen = np.maximum(0.0, OBS_R[None, :] - dist)
    n_hits = int(np.sum(pen > 0.0))
    total_pen = float(np.sum(pen))
    feasible = (n_hits == 0)

    # Radar proximity risk outside the hard boundary (soft risk field within +4m)
    soft_risk = float(np.sum(np.maximum(0.0, (OBS_R[None, :] + 3.0) - dist) * 0.35))
    obs_penalty = 400.0 * n_hits + 180.0 * total_pen

    cost = energy + 12.0 * turn_pen + soft_risk + obs_penalty
    return cost, total_len, energy, turn_pen, min_clr, feasible


def evaluate(P):
    return np.array([path_metrics(ind)[0] for ind in P], dtype=float)


def pso(seed):
    rng = np.random.default_rng(seed)
    w, c1, c2, vmax = 0.7298, 1.49618, 1.49618, 0.2 * L
    X = init_population(rng)
    V = rng.uniform(-vmax, vmax, (POP, D))
    F = evaluate(X)
    P, PF = X.copy(), F.copy()
    g = int(PF.argmin())
    G, GF = P[g].copy(), float(PF[g])
    hist = [GF]
    for _ in range(ITERS):
        r1 = rng.random((POP, D))
        r2 = rng.random((POP, D))
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (G - X), -vmax, vmax)
        X = np.clip(X + V, 0.0, L)
        F = evaluate(X)
        m = F < PF
        P[m], PF[m] = X[m], F[m]
        g = int(PF.argmin())
        if PF[g] < GF:
            G, GF = P[g].copy(), float(PF[g])
        hist.append(GF)
    return G, np.array(hist, dtype=float)


def de(seed):
    """Differential Evolution (DE/rand/1/bin with dithered F)."""
    rng = np.random.default_rng(seed)
    CR = 0.9
    X = init_population(rng)
    F = evaluate(X)
    best_i = int(F.argmin())
    hist = [float(F[best_i])]
    for _ in range(ITERS):
        trials = np.empty_like(X)
        F_mut = rng.uniform(0.4, 0.9)
        for i in range(POP):
            pool = np.delete(np.arange(POP), i)
            r1, r2, r3 = rng.choice(pool, size=3, replace=False)
            mutant = np.clip(X[r1] + F_mut * (X[r2] - X[r3]), 0.0, L)
            cross = rng.random(D) < CR
            cross[rng.integers(0, D)] = True
            trials[i] = np.where(cross, mutant, X[i])
        TF = evaluate(trials)
        improved = TF <= F
        X[improved] = trials[improved]
        F[improved] = TF[improved]
        hist.append(float(F.min()))
    best_i = int(F.argmin())
    return X[best_i].copy(), np.array(hist, dtype=float)


if __name__ == "__main__":
    res = {}
    for name, fn in (("PSO", pso), ("DE", de)):
        sols, hs, ts, feas, lens, engs = [], [], [], [], [], []
        for s in range(RUNS):
            t0 = time.perf_counter()
            sol, h = fn(s)
            ts.append(time.perf_counter() - t0)
            _, plen, eng, _, _, ok = path_metrics(sol)
            sols.append(sol)
            hs.append(h)
            feas.append(ok)
            lens.append(plen)
            engs.append(eng)
        H = np.array(hs)
        res[name] = dict(
            sols=np.array(sols),
            H=H,
            final=H[:, -1],
            t=np.array(ts),
            feas=np.array(feas),
            lens=np.array(lens),
            engs=np.array(engs),
        )
    np.savez("results.npz", **{f"{n}_{k}": v for n, r in res.items() for k, v in r.items()})
    print("Saved results.npz")
