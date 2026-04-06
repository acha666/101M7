from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .schema import Config


def make_plots(model, cfg: Config, sat_grid_path: Path, topo_path: Path, contour_scenarios: int = 2) -> None:
    xs, ys, z = model.xs, model.ys, model.z
    XX, YY = np.meshgrid(xs, ys)

    plt.figure(figsize=(7, 6))
    cf = plt.contourf(XX, YY, z, levels=15, cmap="terrain")
    plt.colorbar(cf, label="Elevation (m)")
    c2 = plt.contour(XX, YY, z, levels=10, colors="k", linewidths=0.4, alpha=0.5)
    plt.clabel(c2, fmt="%g", fontsize=7)
    plt.plot([-20, 20, 20, -20, -20], [-20, -20, 20, 20, -20], "r--", linewidth=2, label="No tank zone")
    plt.scatter([cfg.x], [cfg.y], c="red", s=80, marker="*", label=f"Best tank site ({cfg.x:.0f}, {cfg.y:.0f})")
    if cfg.extra_area > 0:
        plt.scatter([cfg.extra_x], [cfg.extra_y], c="cyan", s=60, marker="^", label=f"Extra catchment ({cfg.extra_x:.0f}, {cfg.extra_y:.0f})")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Site topography and selected locations")
    plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(topo_path, dpi=200)
    plt.close()

    rains, cf_es, sat_noises = model.prepare_scenarios(contour_scenarios, base_seed=2026)
    sat_grid = np.full((len(ys), len(xs)), np.nan, dtype=np.float64)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            if -20 <= x <= 20 and -20 <= y <= 20:
                continue
            cfg_xy = Config(**{**asdict(cfg), "x": float(x), "y": float(y)})
            vals = []
            for k in range(contour_scenarios):
                vals.append(model.simulate(cfg_xy, rains[k], cf_e=cf_es[k], sat_noise=sat_noises[k])["sat_total"])
            sat_grid[j, i] = float(np.mean(vals))

    plt.figure(figsize=(7, 6))
    masked = np.ma.masked_invalid(sat_grid)
    cf = plt.contourf(XX, YY, masked, levels=15, cmap="viridis")
    plt.colorbar(cf, label="Mean robust satisfaction")
    c = plt.contour(XX, YY, masked, levels=10, colors="white", linewidths=0.6, alpha=0.7)
    plt.clabel(c, fmt="%.3f", fontsize=7)
    plt.plot([-20, 20, 20, -20, -20], [-20, -20, 20, 20, -20], "r--", linewidth=2)
    plt.scatter([cfg.x], [cfg.y], c="red", s=80, marker="*", label="Best tank site")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Robust satisfaction contour for the chosen non-location design")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(sat_grid_path, dpi=200)
    plt.close()
