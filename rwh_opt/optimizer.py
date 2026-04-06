from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .schema import Config, MonteCarloSearchSpec


def normalize_optional_fields(cfg: Config) -> Config:
    data = asdict(cfg)
    if data["extra_area"] <= 0:
        data["extra_x"] = 0.0
        data["extra_y"] = 0.0
    if data["np_frac"] <= 0:
        data["np_threshold_l"] = 0.0
    if data["power"] == "diesel":
        data["panel_model"] = None
        data["panel_qty"] = 0
    else:
        if data["panel_qty"] <= 0:
            data["panel_qty"] = 1
    max_threshold = data["storage_vol_m3"] * 1000.0
    data["np_threshold_l"] = float(np.clip(data["np_threshold_l"], 0.0, max_threshold))
    return Config(**data)


def is_reasonable_config(cfg: Config) -> bool:
    if cfg.batt_qty <= 0:
        return False
    if cfg.roof == "none" and cfg.extra_area <= 0:
        return False
    if cfg.extra_area < 0:
        return False
    if cfg.storage_vol_m3 < 1:
        return False
    if cfg.panel_qty < 0:
        return False
    if cfg.power == "solar" and (cfg.panel_model is None or cfg.panel_qty <= 0):
        return False
    if cfg.power == "diesel" and (cfg.panel_model is not None or cfg.panel_qty != 0):
        return False
    if cfg.np_frac < 0 or cfg.np_frac > 0.3:
        return False
    if cfg.np_frac == 0 and cfg.np_threshold_l != 0:
        return False
    if cfg.np_threshold_l < 0 or cfg.np_threshold_l > cfg.storage_vol_m3 * 1000.0:
        return False
    return True


def rounded_step(value: float, step: float, lo: float, hi: float) -> float:
    return float(np.clip(round(value / step) * step, lo, hi))


def sample_from_range(rng: np.random.Generator, lo: int, hi: int, step: int = 1) -> int:
    count = (hi - lo) // step + 1
    return int(lo + step * rng.integers(count))


def sample_np_threshold_l(rng: np.random.Generator, storage_vol_m3: int, step_l: float) -> float:
    max_l = storage_vol_m3 * 1000.0
    levels = int(max_l // step_l)
    return float(step_l * rng.integers(levels + 1))


def sample_random_config(model, spec: MonteCarloSearchSpec, rng: np.random.Generator) -> Config:
    for _ in range(256):
        C = sample_from_range(rng, spec.C_min, spec.C_max, spec.C_step)
        roof = str(rng.choice(spec.roof_values))

        if rng.random() < spec.p_no_extra_catchment:
            extra_area = 0
            extra_x, extra_y = 0.0, 0.0
        else:
            extra_area = sample_from_range(rng, spec.extra_area_min, spec.extra_area_max, spec.extra_area_step)
            extra_x, extra_y = model.extra_points[int(rng.integers(len(model.extra_points)))]

        catch_tank = int(rng.choice(spec.catch_tank_values))
        storage_vol_m3 = sample_from_range(rng, spec.storage_min_m3, spec.storage_max_m3, 1)
        x, y = model.storage_points[int(rng.integers(len(model.storage_points)))]
        tower_h = sample_from_range(rng, spec.tower_min_m, spec.tower_max_m, 1)
        pump = str(rng.choice(spec.pump_values))
        filters = tuple(spec.filter_values[int(rng.integers(len(spec.filter_values)))])
        filter_loc = str(rng.choice(spec.filter_loc_values))
        uv = int(rng.choice(spec.uv_values))
        chem = str(rng.choice(spec.chem_values))

        if rng.random() < spec.p_no_nonpotable:
            np_frac = 0.0
            np_threshold_l = 0.0
        else:
            np_frac = rounded_step(rng.uniform(spec.np_frac_min, spec.np_frac_max), spec.np_frac_step, spec.np_frac_min, spec.np_frac_max)
            np_threshold_l = sample_np_threshold_l(rng, storage_vol_m3, spec.np_threshold_step_l)

        power = str(rng.choice(spec.power_values))
        batt_qty = sample_from_range(rng, spec.batt_qty_min, spec.batt_qty_max, 1)
        if power == "solar":
            panel_choice = rng.choice(spec.panel_model_values)
            # Ensure panel_model is a valid string (not numpy.nan or similar)
            panel_model = str(panel_choice) if panel_choice is not None else spec.panel_model_values[0]
            if panel_model == "nan" or panel_model not in spec.panel_model_values:
                panel_model = spec.panel_model_values[0]
            panel_qty = sample_from_range(rng, spec.panel_qty_min, spec.panel_qty_max, 1)
        else:
            panel_model = None
            panel_qty = 0

        cfg = normalize_optional_fields(
            Config(
                C=C,
                roof=roof,
                extra_area=extra_area,
                extra_x=float(extra_x),
                extra_y=float(extra_y),
                catch_tank=catch_tank,
                storage_vol_m3=storage_vol_m3,
                x=float(x),
                y=float(y),
                tower_h=tower_h,
                pump=pump,
                filters=filters,
                filter_loc=filter_loc,
                uv=uv,
                chem=chem,
                power=power,
                panel_model=panel_model,
                panel_qty=panel_qty,
                batt_qty=batt_qty,
                np_frac=np_frac,
                np_threshold_l=np_threshold_l,
            )
        )
        if is_reasonable_config(cfg):
            return cfg
    raise RuntimeError("Random sampler could not produce a valid configuration after repeated attempts")


def neighbor_storage_point(model, x: float, y: float, rng: np.random.Generator) -> tuple[float, float]:
    ix = model._x_index[float(x)]
    iy = model._y_index[float(y)]
    for _ in range(24):
        nix = int(np.clip(ix + rng.integers(-2, 3), 0, len(model.xs) - 1))
        niy = int(np.clip(iy + rng.integers(-2, 3), 0, len(model.ys) - 1))
        nx = float(model.xs[nix])
        ny = float(model.ys[niy])
        if (nx, ny) in model.storage_points:
            return nx, ny
    return float(x), float(y)


def neighbor_extra_point(model, x: float, y: float, rng: np.random.Generator) -> tuple[float, float]:
    ix = model._x_index[float(x)]
    iy = model._y_index[float(y)]
    for _ in range(24):
        nix = int(np.clip(ix + rng.integers(-2, 3), 0, len(model.xs) - 1))
        niy = int(np.clip(iy + rng.integers(-2, 3), 0, len(model.ys) - 1))
        nx = float(model.xs[nix])
        ny = float(model.ys[niy])
        if (nx, ny) in model.extra_points:
            return nx, ny
    return float(x), float(y)


def mutate_config(parent: Config, model, spec: MonteCarloSearchSpec, rng: np.random.Generator) -> Config:
    data = asdict(parent)

    if rng.random() < 0.18:
        data["C"] = sample_from_range(rng, spec.C_min, spec.C_max, spec.C_step)
    elif rng.random() < 0.60:
        data["C"] = int(np.clip(data["C"] + spec.C_step * rng.integers(-8, 9), spec.C_min, spec.C_max))

    if rng.random() < 0.15:
        data["roof"] = str(rng.choice(spec.roof_values))

    if rng.random() < 0.16:
        if data["extra_area"] <= 0 or rng.random() < 0.25:
            data["extra_area"] = sample_from_range(rng, spec.extra_area_min, spec.extra_area_max, spec.extra_area_step)
            if data["extra_area"] == 0:
                data["extra_x"], data["extra_y"] = 0.0, 0.0
            else:
                data["extra_x"], data["extra_y"] = model.extra_points[int(rng.integers(len(model.extra_points)))]
        else:
            data["extra_area"] = int(np.clip(data["extra_area"] + spec.extra_area_step * rng.integers(-12, 13), spec.extra_area_min, spec.extra_area_max))
            if data["extra_area"] <= 0:
                data["extra_area"] = 0
                data["extra_x"], data["extra_y"] = 0.0, 0.0
            elif rng.random() < 0.55:
                data["extra_x"], data["extra_y"] = neighbor_extra_point(model, data["extra_x"], data["extra_y"], rng)

    if rng.random() < 0.12:
        data["catch_tank"] = int(rng.choice(spec.catch_tank_values))

    if rng.random() < 0.18:
        data["storage_vol_m3"] = int(np.clip(data["storage_vol_m3"] + rng.integers(-6, 7), spec.storage_min_m3, spec.storage_max_m3))

    if rng.random() < 0.22:
        data["x"], data["y"] = neighbor_storage_point(model, data["x"], data["y"], rng)

    if rng.random() < 0.18:
        data["tower_h"] = int(np.clip(data["tower_h"] + rng.integers(-4, 5), spec.tower_min_m, spec.tower_max_m))

    if rng.random() < 0.10:
        data["pump"] = str(rng.choice(spec.pump_values))
    if rng.random() < 0.10:
        data["filters"] = tuple(spec.filter_values[int(rng.integers(len(spec.filter_values)))])
    if rng.random() < 0.10:
        data["filter_loc"] = str(rng.choice(spec.filter_loc_values))
    if rng.random() < 0.10:
        data["uv"] = int(rng.choice(spec.uv_values))
    if rng.random() < 0.10:
        data["chem"] = str(rng.choice(spec.chem_values))

    if rng.random() < 0.16:
        if rng.random() < spec.p_no_nonpotable:
            data["np_frac"] = 0.0
            data["np_threshold_l"] = 0.0
        else:
            data["np_frac"] = rounded_step(rng.uniform(spec.np_frac_min, spec.np_frac_max), spec.np_frac_step, spec.np_frac_min, spec.np_frac_max)
            data["np_threshold_l"] = sample_np_threshold_l(rng, int(data["storage_vol_m3"]), spec.np_threshold_step_l)
    elif data["np_frac"] > 0:
        if rng.random() < 0.50:
            data["np_frac"] = rounded_step(data["np_frac"] + spec.np_frac_step * rng.integers(-16, 17), spec.np_frac_step, spec.np_frac_min, spec.np_frac_max)
        if rng.random() < 0.50:
            step = spec.np_threshold_step_l
            max_threshold = data["storage_vol_m3"] * 1000.0
            data["np_threshold_l"] = float(np.clip(data["np_threshold_l"] + step * rng.integers(-20, 21), 0.0, max_threshold))

    if rng.random() < 0.12:
        data["power"] = str(rng.choice(spec.power_values))

    if data["power"] == "solar":
        if rng.random() < 0.15 or data["panel_model"] is None:
            panel_choice = rng.choice(spec.panel_model_values)
            # Ensure panel_model is a valid string (not numpy.nan or similar)
            data["panel_model"] = str(panel_choice) if panel_choice is not None else spec.panel_model_values[0]
            if data["panel_model"] == "nan" or data["panel_model"] not in spec.panel_model_values:
                data["panel_model"] = spec.panel_model_values[0]
        if rng.random() < 0.30:
            data["panel_qty"] = int(np.clip(data["panel_qty"] + rng.integers(-5, 6), spec.panel_qty_min, spec.panel_qty_max))
            data["panel_qty"] = max(spec.panel_qty_min, data["panel_qty"])
    else:
        data["panel_model"] = None
        data["panel_qty"] = 0

    if rng.random() < 0.30:
        data["batt_qty"] = int(np.clip(data["batt_qty"] + rng.integers(-4, 5), spec.batt_qty_min, spec.batt_qty_max))
        data["batt_qty"] = max(spec.batt_qty_min, data["batt_qty"])

    child = normalize_optional_fields(Config(**data))
    if is_reasonable_config(child):
        return child
    return parent


def cfg_key(cfg: Config) -> tuple:
    return (
        cfg.C,
        cfg.roof,
        cfg.extra_area,
        cfg.extra_x,
        cfg.extra_y,
        cfg.catch_tank,
        cfg.storage_vol_m3,
        cfg.x,
        cfg.y,
        cfg.tower_h,
        cfg.pump,
        cfg.filters,
        cfg.filter_loc,
        cfg.uv,
        cfg.chem,
        cfg.power,
        cfg.panel_model,
        cfg.panel_qty,
        cfg.batt_qty,
        round(cfg.np_frac, 6),
        round(cfg.np_threshold_l, 6),
    )


def rank_frame(df: pd.DataFrame, prefer_feasible: bool = True) -> pd.DataFrame:
    ranked = df.copy()
    ranked["is_fully_feasible"] = (ranked["pass_rate"] >= 0.999999).astype(int)
    if prefer_feasible:
        return ranked.sort_values(
            ["is_fully_feasible", "mean_sat", "p10_sat", "pass_rate", "mean_R", "mean_QD"],
            ascending=[False, False, False, False, False, False],
        )
    return ranked.sort_values(["pass_rate", "mean_sat", "p10_sat", "mean_R", "mean_QD"], ascending=[False, False, False, False, False])


def monte_carlo_optimize(model, spec: MonteCarloSearchSpec, seed: int = 20260405) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    seen: set[tuple] = set()
    records: list[dict] = []

    def evaluate_and_store(cfg: Config, n_scen: int, base_seed: int, stage: str) -> None:
        key = cfg_key(cfg)
        if key in seen:
            return
        seen.add(key)
        agg = model.evaluate(cfg, n_scen=n_scen, base_seed=base_seed + len(records))
        records.append({"stage": stage, **asdict(cfg), **agg})

    for _ in range(spec.global_samples):
        cfg = sample_random_config(model, spec, rng)
        evaluate_and_store(cfg, spec.explore_scenarios, base_seed=11_000, stage="global")

    df_global = rank_frame(pd.DataFrame(records))
    
    def config_from_row(row):
        """Create Config from DataFrame row, handling NaN values properly."""
        data = {}
        for k in Config.__dataclass_fields__.keys():
            val = row[k]
            # Handle NaN values in panel_model field
            if k == "panel_model" and pd.isna(val):
                val = None
            elif k == "panel_model" and isinstance(val, float):
                # If it somehow became a float (including nan), convert back to valid string
                val = None if pd.isna(val) else str(val)
                # If converted to "nan" string, reset to None
                if val == "nan":
                    val = None
            data[k] = val
        cfg = Config(**data)
        # Re-normalize to ensure diesel configs don't have panel_model
        return normalize_optional_fields(cfg)
    
    elites = [config_from_row(row) for _, row in df_global.head(spec.elite_keep).iterrows()]

    for round_idx in range(spec.local_rounds):
        for _ in range(spec.local_children_per_round):
            parent = elites[int(rng.integers(len(elites)))]
            cfg = mutate_config(parent, model, spec, rng)
            evaluate_and_store(cfg, spec.refine_scenarios, base_seed=22_000 + round_idx * 100_000, stage=f"local_{round_idx + 1}")
        ranked = rank_frame(pd.DataFrame(records))
        elites = [config_from_row(row) for _, row in ranked.head(spec.elite_keep).iterrows()]

    ranked_all = rank_frame(pd.DataFrame(records))
    finalists = ranked_all.head(spec.final_keep)
    final_rows = []
    for idx, (_, row) in enumerate(finalists.iterrows()):
        cfg = config_from_row(row)
        agg = model.evaluate(cfg, n_scen=spec.final_scenarios, base_seed=33_000 + idx)
        final_rows.append({"stage": "final", **asdict(cfg), **agg})

    final_df = rank_frame(pd.DataFrame(final_rows))
    best_theoretical = final_df.iloc[0]
    best_reliable = rank_frame(final_df, prefer_feasible=False).iloc[0]
    combined = pd.concat([pd.DataFrame(records), final_df], ignore_index=True, sort=False)
    combined = rank_frame(combined)
    return combined, best_theoretical, best_reliable
