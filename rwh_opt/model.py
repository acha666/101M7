from __future__ import annotations

import math
from dataclasses import asdict
from functools import lru_cache
from typing import Any

import numpy as np

from .accel import detect_device
from .constants import (
    BATTERY_WH,
    CF_EXP_MEAN,
    CF_EXP_SIGMA,
    FILTER_LOC_KEYS,
    PUMP_KEYS,
    ROOF_AREA,
    SAT_NOISE_SIGMA,
    SOLAR_KEYS,
    UV_KEYS,
    VALID_FILTER_TRAINS,
)
from .economics import compute_capital_and_static_terms, simulate_core
from .schema import Config, RuntimeOptions
from .weather import sample_weather_batch_numpy, sample_weather_batch_torch


class Model:
    def __init__(self, weather_data: dict[str, np.ndarray], xs: np.ndarray, ys: np.ndarray, z: np.ndarray, runtime: RuntimeOptions | None = None):
        self.weather_years = [
            weather_data["Station 1 - 2014"],
            weather_data["Station 1 - 2015"],
            weather_data["Station 2 - 2015"],
            weather_data["Station 3 - 2013"],
        ]
        self.weather_weights = np.array([0.35, 0.35, 0.15, 0.15], dtype=np.float64)
        self.weather_weights /= self.weather_weights.sum()
        self.xs = xs.astype(np.float64)
        self.ys = ys.astype(np.float64)
        self.z = z.astype(np.float64)
        self.runtime = runtime or RuntimeOptions()
        self.device = detect_device(self.runtime.device)
        self._grid = {(float(x), float(y)): float(z[j, i]) for j, y in enumerate(ys) for i, x in enumerate(xs)}
        self._x_index = {float(x): i for i, x in enumerate(xs)}
        self._y_index = {float(y): i for i, y in enumerate(ys)}
        self.storage_points = [(float(x), float(y)) for y in ys for x in xs if not (-20 <= x <= 20 and -20 <= y <= 20)]
        self.extra_points = [
            (float(x), float(y))
            for y in ys
            for x in xs
            if not (-20 <= x <= 20 and -20 <= y <= 20) and self._grid[(float(x), float(y))] > 2.5
        ]
        self.best_extra_point = min(self.extra_points, key=lambda p: self.distance_3d(p[0], p[1], 0.0))

    def grid_elev(self, x: float, y: float) -> float:
        key = (float(x), float(y))
        if key not in self._grid:
            raise ValueError(f"({x}, {y}) is not a valid 5 m grid point from the topography table")
        return self._grid[key]

    @lru_cache(None)
    def distance_3d(self, x: float, y: float, tower_h: float) -> float:
        z = self.grid_elev(x, y) + tower_h
        return float(math.sqrt(x * x + y * y + z * z))

    def extra_distance(self, cfg: Config) -> float:
        return 0.0 if cfg.extra_area <= 0 else self.distance_3d(cfg.extra_x, cfg.extra_y, 0.0)

    def encode_config(self, cfg: Config) -> dict[str, Any]:
        if cfg.power == "solar" and (cfg.panel_model is None or cfg.panel_qty <= 0):
            raise ValueError("Solar config requires a valid panel_model and panel_qty > 0")
        if cfg.power == "diesel" and cfg.panel_model is not None:
            raise ValueError("Diesel config must not specify panel_model")
        extra_distance = self.extra_distance(cfg)
        length = self.distance_3d(cfg.x, cfg.y, cfg.tower_h)
        h_storage_pump = self.grid_elev(cfg.x, cfg.y) + cfg.tower_h + 1.5
        h_storage_gravity = self.grid_elev(cfg.x, cfg.y) + cfg.tower_h
        capital_base, annual_fixed_maint, power_ghg_base = compute_capital_and_static_terms(cfg, extra_distance, length)
        if cfg.panel_model is None:
            panel_model_idx = -1
        else:
            try:
                panel_model_idx = SOLAR_KEYS.index(cfg.panel_model)
            except ValueError:
                raise ValueError(f"Invalid panel_model {cfg.panel_model!r}. Valid options are: {SOLAR_KEYS}")
        return {
            "C": cfg.C,
            "roof_area": ROOF_AREA[cfg.roof],
            "extra_area": cfg.extra_area,
            "catch_tank": cfg.catch_tank,
            "storage_cap": cfg.storage_vol_m3 * 1000.0,
            "storage_vol_m3": cfg.storage_vol_m3,
            "pump_idx": PUMP_KEYS.index(cfg.pump),
            "filter_train_idx": VALID_FILTER_TRAINS.index(cfg.filters),
            "filter_loc_up": 1 if cfg.filter_loc == "up" else 0,
            "uv_idx": UV_KEYS.index(cfg.uv),
            "chem_is_chlorine": 1 if cfg.chem == "chlorine" else 0,
            "power_is_solar": 1 if cfg.power == "solar" else 0,
            "panel_model_idx": panel_model_idx,
            "panel_qty": cfg.panel_qty,
            "batt_qty": cfg.batt_qty,
            "np_frac": cfg.np_frac,
            "np_threshold_l": float(cfg.np_threshold_l),
            "length": length,
            "h_storage_pump": h_storage_pump,
            "h_storage_gravity": h_storage_gravity,
            "capital_base": capital_base,
            "annual_fixed_maint": annual_fixed_maint,
            "power_ghg_base": power_ghg_base,
        }

    def prepare_scenarios(self, n_scen: int, base_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.device == "cuda":
            try:
                return sample_weather_batch_torch(self.weather_years, self.weather_weights, n_scen, 5, base_seed, device="cuda")
            except Exception:
                pass
        rng = np.random.default_rng(base_seed)
        return sample_weather_batch_numpy(self.weather_years, self.weather_weights, n_scen, 5, rng)

    def simulate(self, cfg: Config, rain_mm: np.ndarray, cf_e: float, sat_noise: np.ndarray | None = None) -> dict[str, float | bool]:
        enc = self.encode_config(cfg)
        sat_noise_arr = np.zeros(8, dtype=np.float64) if sat_noise is None else np.asarray(sat_noise, dtype=np.float64)
        out = simulate_core(np.asarray(rain_mm, dtype=np.float64), sat_noise_arr, cf_e=float(cf_e), **enc)
        return {
            "sat_total": float(out[0]),
            "all_req_ok": bool(out[1] >= 0.5),
            "q_demand": float(out[2]),
            "cR": float(out[3]),
            "G": float(out[4]),
            "E": float(out[5]),
            "M": float(out[6]),
            "R": float(out[7]),
            "overflow_total_L": float(out[8]),
        }

    def evaluate(self, cfg: Config, n_scen: int, base_seed: int) -> dict[str, float]:
        enc = self.encode_config(cfg)
        rains, cf_es, sat_noises = self.prepare_scenarios(n_scen=n_scen, base_seed=base_seed)
        results = np.empty((n_scen, 9), dtype=np.float64)
        for i in range(n_scen):
            results[i] = simulate_core(rains[i], sat_noises[i], cf_e=float(cf_es[i]), **enc)
        sat = results[:, 0]
        ok = results[:, 1]
        qd = results[:, 2]
        cR = results[:, 3]
        Gm = results[:, 4]
        Em = results[:, 5]
        Mm = results[:, 6]
        Rm = results[:, 7]
        return {
            "pass_rate": float(ok.mean()),
            "mean_sat": float(sat.mean()),
            "p10_sat": float(np.quantile(sat, 0.10)),
            "mean_R": float(Rm.mean()),
            "mean_QD": float(qd.mean()),
            "mean_cR": float(cR.mean()),
            "mean_G": float(Gm.mean()),
            "mean_E": float(Em.mean()),
            "mean_M": float(Mm.mean()),
        }
