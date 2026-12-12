# Autonomous UAV Path Planning: PSO vs. Differential Evolution (DE)

Comparative simulation study of **Particle Swarm Optimization (PSO)** and **Differential Evolution (`DE/rand/1/bin`)** for 2D/3D autonomous drone trajectory planning through radar threat zones and a spatially varying wind field.

## Project Structure

- `drone_pso_de.py` — Runs 30 paired simulations (`POP = 40`, `ITERS = 200`, `8,040` evaluations/run) using Catmull-Rom spline waypoints, aerodynamic wind energy, turn curvature, and radar no-fly zone clearance (`1.2 m` safety buffer). Saves outputs to `results.npz`.
- `analyze.py` — Computes summary statistics (median, IQR, mean, SD, feasibility rate, runtime), runs the paired Wilcoxon signed-rank test, and generates plots `f1.png`–`f4.png`.
- `simulation.html` — Self-contained interactive 2D Tactical Radar & 3D Airspace Mission Simulator with live swarm/population visualization and a 30-run benchmark inspector.
- `launch_simulation.py` — Opens `simulation.html` in the default web browser when executed from VS Code or terminal.

## Quick Start

```bash
# Run statistical analysis and regenerate plots
python analyze.py

# Open the interactive 2D/3D browser simulation
python launch_simulation.py

# Re-run the full 30-seed Python benchmark (~2.5 min)
python drone_pso_de.py
```

## Key Benchmark Findings (30 Paired Runs)

| Metric | PSO | DE (`DE/rand/1/bin`) |
| --- | --- | --- |
| Median Mission Cost (IQR) | **151.94** (45.19) | 195.50 (34.58) |
| Mean ± SD Cost | 216.52 ± 323.82 | 190.37 ± 26.05 |
| Best / Worst Cost | **109.61** / 1917.98 | 167.44 / 294.87 |
| Collision-Free Runs | 29 / 30 | **30 / 30** |
| Mean Path Length | **138.28 m** | 175.09 m |
| Mean Wind Energy | **145.55** | 183.51 |
| Runtime per Run | **2.35 s** | 2.65 s |

- **Wilcoxon paired test**: `p = 0.00322` (PSO wins **24 / 30**, DE wins **6 / 30**).
- **Takeaway**: PSO achieves significantly lower path cost, shorter slalom trajectories, and faster convergence, while `DE/rand/1/bin` provides 100% collision-free reliability (`30/30`).
