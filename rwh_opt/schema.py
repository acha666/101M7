from __future__ import annotations

from dataclasses import dataclass

from .constants import VALID_FILTER_TRAINS


@dataclass(frozen=True)
class Config:
    C: int
    roof: str
    extra_area: int
    extra_x: float
    extra_y: float
    catch_tank: int
    storage_vol_m3: int
    x: float
    y: float
    tower_h: int
    pump: str
    filters: tuple[int, ...]
    filter_loc: str
    uv: int
    chem: str
    power: str
    panel_model: str | None
    panel_qty: int
    batt_qty: int
    np_frac: float
    np_threshold_l: float


@dataclass(frozen=True)
class MonteCarloSearchSpec:
    roof_values: tuple[str, ...] = ("none", "half", "full")
    catch_tank_values: tuple[int, ...] = (400, 1500, 2500, 5000, 10000)
    pump_values: tuple[str, ...] = ("A", "B", "C")
    filter_values: tuple[tuple[int, ...], ...] = VALID_FILTER_TRAINS
    filter_loc_values: tuple[str, ...] = ("up", "down")
    uv_values: tuple[int, ...] = (36, 40, 50)
    chem_values: tuple[str, ...] = ("chlorine", "ozone")
    power_values: tuple[str, ...] = ("solar", "diesel")
    panel_model_values: tuple[str, ...] = ("HES-260", "SW-80", "HES-305P")

    C_min: int = 125
    C_max: int = 745
    C_step: int = 5

    extra_area_min: int = 0
    extra_area_max: int = 400
    extra_area_step: int = 5
    p_no_extra_catchment: float = 0.30

    storage_min_m3: int = 1
    storage_max_m3: int = 50

    tower_min_m: int = 0
    tower_max_m: int = 25

    panel_qty_min: int = 1
    panel_qty_max: int = 30

    batt_qty_min: int = 1
    batt_qty_max: int = 20

    np_frac_min: float = 0.0
    np_frac_max: float = 0.30
    np_frac_step: float = 0.005
    p_no_nonpotable: float = 0.40
    np_threshold_step_l: float = 25.0

    global_samples: int = 7000
    elite_keep: int = 80
    local_rounds: int = 3
    local_children_per_round: int = 3200
    explore_scenarios: int = 24
    refine_scenarios: int = 80
    final_scenarios: int = 320
    final_keep: int = 24

    contour_scenarios: int = 2


@dataclass(frozen=True)
class RuntimeOptions:
    device: str = "auto"
    enable_numba: bool = True
