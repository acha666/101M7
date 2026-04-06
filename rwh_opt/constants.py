from __future__ import annotations

import math
import numpy as np

D = 0.02
RHO = 1000.0
G = 9.81
F = 0.05
A_PIPE = math.pi * D**2 / 4.0

DAYLIGHT_HOURS = np.array([8.50, 10, 11.8, 13.6, 15.3, 16, 15.75, 14.2, 12.5, 10.75, 9, 8.25], dtype=np.float64)
MONTH_INDEX = np.concatenate(
    [np.repeat(m, days) for m, days in enumerate([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], start=1)]
).astype(np.int64)

WEIGHT_MIDPOINTS = {"C": 20.5, "cR": 20.5, "E": 12.5, "G": 12.5, "M": 12.5, "NP": 7.0, "QD": 7.0, "R": 12.5}
WEIGHTS = {k: v / sum(WEIGHT_MIDPOINTS.values()) for k, v in WEIGHT_MIDPOINTS.items()}
WEIGHTS_ARRAY = np.array([WEIGHTS[k] for k in ["C", "cR", "E", "G", "M", "NP", "QD", "R"]], dtype=np.float64)

ROOF_AREA = {"none": 0.0, "half": 50.0, "full": 100.0}
ROOF_COST = {"none": 0.0, "half": 150.0, "full": 350.0}
ROOF_KEYS = ("none", "half", "full")

PUMP_KEYS = ("A", "B", "C")
PUMP_A = np.array([-0.0172, -0.0039, -0.0151], dtype=np.float64)
PUMP_B = np.array([-0.3605, -0.0960, -0.5516], dtype=np.float64)
PUMP_C = np.array([150.9, 237.86, 356.8], dtype=np.float64)
PUMP_EFF_A = np.array([0.70, 0.94, 0.72], dtype=np.float64)
PUMP_EFF_B = np.array([0.39, 0.85, 0.55], dtype=np.float64)
PUMP_QMAX = np.array([83.7, 245.7, 136.5], dtype=np.float64)
PUMP_COST = np.array([640.0, 1250.0, 3250.0], dtype=np.float64)
PUMP_MTBF_H = np.array([900.0, 1650.0, 1800.0], dtype=np.float64)

UV_KEYS = (36, 40, 50)
UV_COST = np.array([500.0, 600.0, 850.0], dtype=np.float64)
UV_BULB_COST = np.array([60.0, 80.0, 110.0], dtype=np.float64)
UV_POWER_W = np.array([36.0, 40.0, 50.0], dtype=np.float64)
UV_QMAX = np.array([25.0, 35.0, 40.0], dtype=np.float64)

SOLAR_KEYS = ("HES-260", "SW-80", "HES-305P")
SOLAR_AREA = np.array([1.6, 0.62, 2.0], dtype=np.float64)
SOLAR_COST = np.array([550.0, 205.0, 450.0], dtype=np.float64)
SOLAR_EFF = np.array([0.17, 0.15, 0.16], dtype=np.float64)
SOLAR_GHG = np.array([496.0, 192.0, 620.0], dtype=np.float64)

BATTERY_WH = 2000.0
BATTERY_COST = 390.0
BATTERY_EFF_IN = 0.96
BATTERY_EFF_OUT = 0.96
BATTERY_GHG = 240.0

INVERTER_COST = 2369.0
INVERTER_EFF = 0.92
INVERTER_GHG = 100.0

GENERATOR_COST = 3250.0
GENERATOR_EFF = 0.35
GENERATOR_SHIP_COST_100L = 325.0
GENERATOR_DIESEL_MJ_L = 40.0
GENERATOR_GHG_BUILD = 1250.0
GENERATOR_GHG_L = 3.25

CHEM_KEYS = ("chlorine", "ozone")
CHEM_CAPITAL = {"chlorine": 700.0, "ozone": 4000.0}

FILTER_INIT = {200: 100.0, 5: 110.0, 1: 125.0}
FILTER_REPL = {200: 50.0, 5: 60.0, 1: 75.0}
FILTER_CF_FACTOR = {200: 0.00417, 5: 0.0833, 1: 0.167}
FILTER_CAP = {
    (1, ()): 5000.0,
    (1, (5,)): 20000.0,
    (1, (200,)): 15000.0,
    (1, (200, 5)): 20000.0,
    (5, ()): 10000.0,
    (5, (200,)): 20000.0,
    (200, ()): 25000.0,
}
VALID_FILTER_TRAINS = ((1,), (5, 1), (200, 1), (200, 5, 1))
FILTER_LOC_KEYS = ("up", "down")

FILTER_STAGE_COUNT = np.zeros(len(VALID_FILTER_TRAINS), dtype=np.int64)
FILTER_STAGE_CAP = np.zeros((len(VALID_FILTER_TRAINS), 3), dtype=np.float64)
FILTER_STAGE_REPL = np.zeros((len(VALID_FILTER_TRAINS), 3), dtype=np.float64)
FILTER_STAGE_CF = np.zeros((len(VALID_FILTER_TRAINS), 3), dtype=np.float64)
FILTER_INIT_TOTAL = np.zeros(len(VALID_FILTER_TRAINS), dtype=np.float64)
for train_idx, train in enumerate(VALID_FILTER_TRAINS):
    FILTER_STAGE_COUNT[train_idx] = len(train)
    FILTER_INIT_TOTAL[train_idx] = float(sum(FILTER_INIT[f] for f in train))
    for stage_idx, filt in enumerate(train):
        upstream = tuple(train[:stage_idx])
        FILTER_STAGE_CAP[train_idx, stage_idx] = FILTER_CAP[(filt, upstream)]
        FILTER_STAGE_REPL[train_idx, stage_idx] = FILTER_REPL[filt]
        FILTER_STAGE_CF[train_idx, stage_idx] = FILTER_CF_FACTOR[filt]

CATCH_TANK_COST = {400: 200.0, 1500: 500.0, 2500: 900.0, 5000: 1500.0, 10000: 2000.0}
CATCH_TANK_KEYS = tuple(CATCH_TANK_COST.keys())

TOWER_COST_VOL_COEF = 25.0
TOWER_COST_H_COEF = 150.0
TOWER_COST_VOL_EXP = 1.6
TOWER_COST_H_EXP = 1.8

WATER_SHORTFALL_DAILY_COST = 90.0
NON_POTABLE_CAPITAL = 250.0
PIPE_COST_PER_M = 40.0
STORAGE_COST_PER_M3 = 300.0
EXTRA_CATCHMENT_BASE_COST = 500.0
EXTRA_CATCHMENT_AREA_COST = 10.0
EXTRA_CATCHMENT_DISTANCE_COST = 40.0

CF_EXP_MEAN = 21075.0
CF_EXP_SIGMA = 200.0
SAT_NOISE_SIGMA = 0.015
