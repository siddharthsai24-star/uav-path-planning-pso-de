"""Statistical analysis and plotting for UAV Spline + Wind Mission (PSO vs DE)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from drone_pso_de import L, START, GOAL, OBSTACLES, SAFETY_MARGIN, catmull_rom_path, wind_vector

z = np.load("results.npz")

for n in ("PSO", "DE"):
    f = z[n + "_final"]
    t = z[n + "_t"]
    feas = z[n + "_feas"]
    lens = z[n + "_lens"]
    engs = z[n + "_engs"]
    q = np.percentile(f, [25, 75])
    print(
        f"{n}: cost mean={f.mean():.2f}, med={np.median(f):.2f}, std={f.std(ddof=1):.2f}, "
        f"iqr={q[1]-q[0]:.2f}, best={f.min():.2f}, worst={f.max():.2f}, "
        f"feasible={int(feas.sum())}/30, len_mean={lens.mean():.2f}, "
        f"eng_mean={engs.mean():.2f}, time={t.mean():.3f}+-{t.std():.3f}s"
    )

a, b = z["PSO_final"], z["DE_final"]
print("Wilcoxon p =", stats.wilcoxon(a, b).pvalue, "PSO wins:", int((a < b).sum()), "DE wins:", int((b < a).sum()))

col = {"PSO": "tab:blue", "DE": "tab:orange"}

# f1: Convergence (median + IQR)
plt.figure(figsize=(6.6, 4.0))
for n in col:
    H = z[n + "_H"]
    med = np.median(H, axis=0)
    q25, q75 = np.percentile(H, [25, 75], axis=0)
    plt.plot(med, color=col[n], lw=2, label=f"{n} (median & IQR)")
    plt.fill_between(range(len(med)), q25, q75, color=col[n], alpha=0.2)
plt.yscale("log")
plt.title("Convergence (Median & IQR over 30 runs, log cost)")
plt.xlabel("Iteration (40 evaluations each)")
plt.ylabel("Best mission cost so far (log scale)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("f1.png", dpi=200)

# f2: Final cost boxplot
plt.figure(figsize=(6.4, 3.8))
plt.boxplot([a, b], showfliers=True)
plt.xticks([1, 2], [f"PSO ({int(z['PSO_feas'].sum())}/30 feasible)", f"DE ({int(z['DE_feas'].sum())}/30 feasible)"])
plt.yscale("log")
plt.ylabel("Final mission cost (log scale)")
plt.title("Final Mission Cost Distribution over 30 Runs")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig("f2.png", dpi=200)

# f3: Runtime comparison
plt.figure(figsize=(6.2, 3.3))
plt.bar(["PSO", "DE"], [z["PSO_t"].mean(), z["DE_t"].mean()],
        yerr=[z["PSO_t"].std(), z["DE_t"].std()], color=list(col.values()), capsize=5)
plt.ylabel("Runtime per run (s)")
plt.title("Runtime (8,040 evaluations per run)")
plt.tight_layout()
plt.savefig("f3.png", dpi=200)

# f4: Smooth spline paths + wind field
gx, gy = np.meshgrid(np.linspace(5, 95, 11), np.linspace(5, 95, 11))
gxy = np.stack([gx, gy], axis=-1)
gw = wind_vector(gxy)

fig, ax = plt.subplots(1, 2, figsize=(7.8, 4.1))
for axis, n in zip(ax, col):
    f = z[n + "_final"]
    med_idx = int(np.argsort(f)[len(f) // 2])
    best_idx = int(np.argmin(f))
    axis.quiver(gx, gy, gw[..., 0], gw[..., 1], color="#94a3b8", alpha=0.45, scale=45)
    for cx, cy, r in OBSTACLES:
        axis.add_patch(plt.Circle((cx, cy), r + SAFETY_MARGIN, color="#ef4444", alpha=0.14, ls="--", lw=1))
        axis.add_patch(plt.Circle((cx, cy), r, color="#dc2626", alpha=0.35))
    for idx, style, lbl in ((med_idx, "-", f"Median (#{med_idx}: {f[med_idx]:.1f})"),
                            (best_idx, "--", f"Best (#{best_idx}: {f[best_idx]:.1f})")):
        pts = catmull_rom_path(z[n + "_sols"][idx])
        axis.plot(pts[:, 0], pts[:, 1], style, color=col[n], lw=2.2 if style == "-" else 1.5,
                  alpha=0.95 if style == "-" else 0.75, label=lbl)
    axis.plot(START[0], START[1], "gs", markersize=8, label="Start")
    axis.plot(GOAL[0], GOAL[1], "k*", markersize=10, label="Goal")
    axis.set_xlim(0, L)
    axis.set_ylim(0, L)
    axis.set_aspect("equal")
    axis.set_title(f"{n} Smooth Spline Paths")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.legend(fontsize=7.2, loc="upper left")
plt.tight_layout()
plt.savefig("f4.png", dpi=200)
print("Saved f1.png - f4.png")
