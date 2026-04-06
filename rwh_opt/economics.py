from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
from numba import njit

from .constants import (
    A_PIPE,
    BATTERY_COST,
    BATTERY_GHG,
    BATTERY_WH,
    CHEM_CAPITAL,
    CATCH_TANK_COST,
    EXTRA_CATCHMENT_AREA_COST,
    EXTRA_CATCHMENT_BASE_COST,
    EXTRA_CATCHMENT_DISTANCE_COST,
    FILTER_INIT_TOTAL,
    FILTER_STAGE_CAP,
    FILTER_STAGE_CF,
    FILTER_STAGE_COUNT,
    FILTER_STAGE_REPL,
    G,
    GENERATOR_COST,
    GENERATOR_DIESEL_MJ_L,
    GENERATOR_EFF,
    GENERATOR_GHG_BUILD,
    GENERATOR_GHG_L,
    GENERATOR_SHIP_COST_100L,
    SOLAR_KEYS,
    INVERTER_COST,
    INVERTER_EFF,
    INVERTER_GHG,
    NON_POTABLE_CAPITAL,
    PIPE_COST_PER_M,
    PUMP_A,
    PUMP_B,
    PUMP_C,
    PUMP_COST,
    PUMP_EFF_A,
    PUMP_EFF_B,
    PUMP_MTBF_H,
    PUMP_QMAX,
    RHO,
    ROOF_AREA,
    ROOF_COST,
    SAT_NOISE_SIGMA,
    SOLAR_AREA,
    SOLAR_COST,
    SOLAR_EFF,
    SOLAR_GHG,
    STORAGE_COST_PER_M3,
    TOWER_COST_H_COEF,
    TOWER_COST_H_EXP,
    TOWER_COST_VOL_COEF,
    TOWER_COST_VOL_EXP,
    UV_BULB_COST,
    UV_COST,
    UV_POWER_W,
    UV_QMAX,
    WATER_SHORTFALL_DAILY_COST,
    WEIGHTS_ARRAY,
    DAYLIGHT_HOURS,
    MONTH_INDEX,
)
from .schema import Config


@njit(cache=True)
def q_to_v(q_lpm: float) -> float:
    return q_lpm / 1000.0 / 60.0 / A_PIPE


@njit(cache=True)
def pump_pressure_pa(q_lpm: float, pump_idx: int) -> float:
    return max(0.0, (PUMP_A[pump_idx] * q_lpm * q_lpm + PUMP_B[pump_idx] * q_lpm + PUMP_C[pump_idx]) * 1000.0)


@njit(cache=True)
def pump_eta(q_lpm: float, pump_idx: int) -> float:
    x = max(q_lpm / PUMP_QMAX[pump_idx], 0.0)
    val = math.exp(x) - 1.0 - 1.72 * x**4
    return max(1e-6, 1.2 * PUMP_EFF_A[pump_idx] * (max(val, 0.0) ** PUMP_EFF_B[pump_idx]))


@njit(cache=True)
def line_loss_pa(q_lpm: float, length_m: float, K: float, cf_total: float, f_factor: float, pipe_d: float) -> float:
    v = q_to_v(q_lpm)
    return (f_factor * length_m / pipe_d + K) * 0.5 * RHO * v * v + cf_total * v


@njit(cache=True)
def sat_inc(x: float, x0: float, x1: float) -> float:
    x = min(max(x, x0), x1)
    return 0.5 * (1.0 - math.cos((x - x0) / (x1 - x0) * math.pi))


@njit(cache=True)
def sat_dec(x: float, x0: float, x1: float) -> float:
    x = min(max(x, x0), x1)
    return 0.5 * (1.0 + math.cos((x - x0) / (x1 - x0) * math.pi))


@njit(cache=True)
def risk_likelihood(days_between: float) -> float:
    d = min(max(days_between, 1.0), 365.0)
    out = 4.0 - 0.5 * math.log(d)
    return min(max(out, 1.0), 4.0)


@njit(cache=True)
def solve_pump_flow_numba(pump_idx: int, filter_train_idx: int, filter_loc_up: int, cf_e: float, h_storage: float, length: float) -> float:
    cf_up = 0.0
    if filter_loc_up == 1:
        for stage in range(FILTER_STAGE_COUNT[filter_train_idx]):
            cf_up += FILTER_STAGE_CF[filter_train_idx, stage] * cf_e
    if pump_pressure_pa(0.0, pump_idx) <= RHO * G * h_storage:
        return 0.0
    lo = 0.0
    hi = PUMP_QMAX[pump_idx]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lhs = pump_pressure_pa(mid, pump_idx)
        rhs = RHO * G * h_storage + line_loss_pa(mid, length, 8.0, cf_up, 0.05, 0.02)
        if lhs >= rhs:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True)
def solve_qd_numba(uv_idx: int, filter_train_idx: int, filter_loc_up: int, cf_e: float, h_storage: float, length: float) -> float:
    cf_down = 0.0
    if filter_loc_up == 0:
        for stage in range(FILTER_STAGE_COUNT[filter_train_idx]):
            cf_down += FILTER_STAGE_CF[filter_train_idx, stage] * cf_e
    avail = RHO * G * h_storage
    if avail <= 0.0:
        return 0.0
    hi = 1000.0
    while line_loss_pa(hi, length, 12.0, cf_down, 0.05, 0.02) < avail and hi < 5000.0:
        hi *= 2.0
    lo = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if line_loss_pa(mid, length, 12.0, cf_down, 0.05, 0.02) <= avail:
            lo = mid
        else:
            hi = mid
    return min(lo, UV_QMAX[uv_idx])


@njit(cache=True)
def simulate_core(
    rain_mm: np.ndarray,
    sat_noise: np.ndarray,
    C: int,
    roof_area: float,
    extra_area: int,
    catch_tank: int,
    storage_cap: float,
    storage_vol_m3: int,
    pump_idx: int,
    filter_train_idx: int,
    filter_loc_up: int,
    uv_idx: int,
    chem_is_chlorine: int,
    power_is_solar: int,
    panel_model_idx: int,
    panel_qty: int,
    batt_qty: int,
    np_frac: float,
    np_threshold_l: float,
    length: float,
    h_storage_pump: float,
    h_storage_gravity: float,
    capital_base: float,
    annual_fixed_maint: float,
    power_ghg_base: float,
    cf_e: float,
) -> np.ndarray:
    q_pump = solve_pump_flow_numba(pump_idx, filter_train_idx, filter_loc_up, cf_e, h_storage_pump, length)
    qd = solve_qd_numba(uv_idx, filter_train_idx, filter_loc_up, cf_e, h_storage_gravity, length)
    if q_pump <= 0.0:
        return np.array([0.0, 0.0, qd, 999.0, 999.0, 999.0, 999.0, 0.0, 0.0], dtype=np.float64)

    area_total = roof_area + extra_area
    storage = 0.0
    np_total = 0.0
    met_days = 0
    active_days = 0
    maint = 0.0
    op_cost = 0.0
    chlorine_refills = 0
    diesel_l_total = 0.0
    filter_used = np.zeros(3, dtype=np.float64)
    chlorine_solution_g = 0.0
    batt_wh_cap = batt_qty * BATTERY_WH
    soc = batt_wh_cap
    pump_running_h = 0.0
    uv_operating_days = 0
    overflow_total = 0.0
    p_restr = 0.0
    if filter_loc_up == 1:
        cf_up = 0.0
        for stage in range(FILTER_STAGE_COUNT[filter_train_idx]):
            cf_up += FILTER_STAGE_CF[filter_train_idx, stage] * cf_e
        p_restr = line_loss_pa(q_pump, length, 8.0, cf_up, 0.05, 0.02)

    for day in range(rain_mm.shape[0]):
        month = MONTH_INDEX[day % 365] - 1
        consumption_on = 1 if day >= 31 else 0
        uv_on = consumption_on

        delivered_today = 0.0
        if consumption_on == 1:
            active_days += 1
            if uv_on == 1:
                delivered_today = storage if storage < C else float(C)
            if delivered_today >= C:
                storage -= C
                met_days += 1
            else:
                storage = 0.0
                op_cost += WATER_SHORTFALL_DAILY_COST

        np_today = 0.0
        if consumption_on == 1 and np_frac > 0.0 and storage > np_threshold_l:
            reserve_excess = storage - np_threshold_l
            target = np_frac * C
            np_today = target if target < reserve_excess else reserve_excess
            if np_today < 0.0:
                np_today = 0.0
            storage -= np_today
        np_total += np_today

        q_collected_raw = rain_mm[day] * area_total
        q_collected = q_collected_raw if q_collected_raw < catch_tank else float(catch_tank)

        pumped_volume = 0.0
        e_pump_wh = 0.0
        e_ozone_wh = 0.0
        e_uv_wh = UV_POWER_W[uv_idx] * 24.0 if uv_on == 1 else 0.0

        if q_collected > 0.0:
            e_water_j = (q_collected / 1000.0) * (RHO * G * h_storage_pump + p_restr)
            e_pump_wh = e_water_j / pump_eta(q_pump, pump_idx) / 3600.0
            if chem_is_chlorine == 0:
                e_ozone_wh = q_collected * 0.005 * 2e6 / 3600.0

        if power_is_solar == 1:
            gen_wh = panel_qty * SOLAR_AREA[panel_model_idx] * SOLAR_EFF[panel_model_idx] * 275.0 * DAYLIGHT_HOURS[month]
            soc = min(batt_wh_cap, soc + gen_wh * 0.96)
            req_uv = e_uv_wh / 0.96 if e_uv_wh > 0.0 else 0.0
            if soc >= req_uv:
                soc -= req_uv
            else:
                soc = 0.0
            req_ac = (e_pump_wh + e_ozone_wh) / (0.96 * INVERTER_EFF) if q_collected > 0.0 else 0.0
            if soc >= req_ac:
                soc -= req_ac
                pumped_volume = q_collected
        else:
            pumped_volume = q_collected
            diesel_side_uv_wh = e_uv_wh / (0.96 * 0.96) if e_uv_wh > 0.0 else 0.0
            total_load_wh = e_pump_wh + e_ozone_wh + diesel_side_uv_wh
            diesel_l_total += total_load_wh * 3600.0 / 1e6 / (GENERATOR_DIESEL_MJ_L * GENERATOR_EFF)

        if pumped_volume > 0.0:
            pump_running_h += (pumped_volume / q_pump) / 60.0
            while pump_running_h >= PUMP_MTBF_H[pump_idx]:
                pump_running_h -= PUMP_MTBF_H[pump_idx]
                maint += 1.0
                op_cost += PUMP_COST[pump_idx]
            if chem_is_chlorine == 1:
                chlorine_solution_g += 0.125 * pumped_volume
            q_stored = pumped_volume
            free_space = storage_cap - storage
            if q_stored > free_space:
                q_stored = free_space if free_space > 0.0 else 0.0
            overflow_total += pumped_volume - q_stored
            storage += q_stored

        through = pumped_volume if filter_loc_up == 1 else delivered_today
        if through > 0.0:
            due_any = 0
            for stage in range(FILTER_STAGE_COUNT[filter_train_idx]):
                filter_used[stage] += through
                if filter_used[stage] >= FILTER_STAGE_CAP[filter_train_idx, stage]:
                    due_any = 1
            if due_any == 1:
                maint += 1.0
                for stage in range(FILTER_STAGE_COUNT[filter_train_idx]):
                    if filter_used[stage] >= FILTER_STAGE_CAP[filter_train_idx, stage]:
                        filter_used[stage] = 0.0
                        op_cost += FILTER_STAGE_REPL[filter_train_idx, stage]

        while chlorine_solution_g >= 4400.0:
            chlorine_solution_g -= 4400.0
            chlorine_refills += 1
            maint += 1.0
            op_cost += 100.0

        if uv_on == 1:
            uv_operating_days += 1
            if uv_operating_days % 365 == 0:
                maint += 1.0
                op_cost += UV_BULB_COST[uv_idx]
        if day % 365 == 364:
            maint += annual_fixed_maint

    shipments = 0
    if power_is_solar == 0:
        shipments = math.ceil(diesel_l_total / 100.0) if diesel_l_total > 0.0 else 0
        oil_changes = math.floor(diesel_l_total / 250.0)
        maint += shipments + oil_changes
        op_cost += shipments * GENERATOR_SHIP_COST_100L + oil_changes * 50.0
        power_ghg_base += diesel_l_total * GENERATOR_GHG_L

    total_cost = capital_base + op_cost
    cR = total_cost / 110000.0 * 100.0
    promised_liters = C * rain_mm.shape[0]
    existing_ghg = promised_liters * 6.5 / 1000.0 + 2408.0
    G_metric = (power_ghg_base + 2408.0) / existing_ghg * 100.0

    if chlorine_refills == 0 and shipments == 0:
        E_metric = 1.0
    else:
        E_metric = 0.0
        if chlorine_refills > 0:
            l = risk_likelihood(rain_mm.shape[0] / chlorine_refills)
            E_metric += 4.0 * l + 3.0 * l
        if shipments > 0:
            l = risk_likelihood(rain_mm.shape[0] / shipments)
            E_metric += 2.0 * l + 3.0 * l

    R_metric = 0.0 if active_days == 0 else met_days * 365.0 / active_days
    M_metric = maint / 5.0
    NP_metric = 0.0 if active_days == 0 else np_total / active_days

    sat_parts = np.empty(8, dtype=np.float64)
    sat_parts[0] = sat_inc(C, 125.0, 745.0)
    sat_parts[1] = sat_dec(cR, 30.0, 115.0)
    sat_parts[2] = sat_dec(E_metric, 1.0, 24.0)
    sat_parts[3] = sat_dec(G_metric, 15.0, 110.0)
    sat_parts[4] = sat_dec(M_metric, 10.0, 60.0)
    sat_parts[5] = sat_inc(NP_metric, 0.0, 0.3 * C)
    sat_parts[6] = sat_inc(qd, 18.0, 40.0)
    sat_parts[7] = sat_inc(R_metric, 200.0, 365.0)

    for i in range(8):
        sat_parts[i] = min(max(sat_parts[i] + sat_noise[i], 0.0), 1.0)
    sat_total = 0.0
    for i in range(8):
        sat_total += WEIGHTS_ARRAY[i] * sat_parts[i]

    all_req_ok = 1.0 if (cR <= 115.0 and E_metric <= 24.0 and G_metric <= 110.0 and M_metric <= 60.0 and qd >= 18.0 and R_metric >= 200.0) else 0.0
    return np.array([sat_total, all_req_ok, qd, cR, G_metric, E_metric, M_metric, R_metric, overflow_total], dtype=np.float64)


def compute_capital_and_static_terms(cfg: Config, extra_distance: float, length: float) -> tuple[float, float, float]:
    capital = 0.0
    capital += ROOF_COST[cfg.roof]
    if cfg.extra_area > 0:
        capital += EXTRA_CATCHMENT_BASE_COST + EXTRA_CATCHMENT_AREA_COST * cfg.extra_area + EXTRA_CATCHMENT_DISTANCE_COST * extra_distance
    capital += CATCH_TANK_COST[cfg.catch_tank]
    capital += STORAGE_COST_PER_M3 * cfg.storage_vol_m3
    capital += PIPE_COST_PER_M * (2.0 * length)
    if cfg.tower_h > 0:
        capital += TOWER_COST_VOL_COEF * cfg.storage_vol_m3**TOWER_COST_VOL_EXP + TOWER_COST_H_COEF * cfg.tower_h**TOWER_COST_H_EXP
    capital += PUMP_COST[["A", "B", "C"].index(cfg.pump)]
    capital += FILTER_INIT_TOTAL[((1,), (5, 1), (200, 1), (200, 5, 1)).index(cfg.filters)]
    capital += UV_COST[[36, 40, 50].index(cfg.uv)]
    capital += CHEM_CAPITAL[cfg.chem]
    capital += NON_POTABLE_CAPITAL if cfg.np_frac > 0 else 0.0

    annual_fixed_maint = 0.0
    power_ghg = 0.0
    if cfg.power == "solar":
        if cfg.panel_model is None or cfg.panel_qty <= 0:
            raise ValueError("Solar config requires panel_model and panel_qty > 0")
        try:
            panel_idx = list(SOLAR_KEYS).index(cfg.panel_model)
        except ValueError:
            raise ValueError(f"Invalid panel_model {cfg.panel_model!r}. Valid options are: {SOLAR_KEYS}")
        capital += cfg.panel_qty * SOLAR_COST[panel_idx] + cfg.batt_qty * BATTERY_COST + INVERTER_COST
        power_ghg += cfg.panel_qty * SOLAR_GHG[panel_idx] + cfg.batt_qty * BATTERY_GHG + INVERTER_GHG
        annual_fixed_maint += 4.0
    else:
        capital += GENERATOR_COST + cfg.batt_qty * BATTERY_COST
        power_ghg += GENERATOR_GHG_BUILD + cfg.batt_qty * BATTERY_GHG
    return capital, annual_fixed_maint, power_ghg
