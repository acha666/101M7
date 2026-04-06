from __future__ import annotations

from pathlib import Path

from rwh_opt.economics import compute_capital_and_static_terms
from rwh_opt.model import Model
from rwh_opt.schema import Config, RuntimeOptions
from rwh_opt.topo import parse_topography
from rwh_opt.weather import generate_demo_weather


def make_model() -> Model:
    weather = generate_demo_weather()
    xs, ys, z = parse_topography()
    return Model(weather, xs, ys, z, runtime=RuntimeOptions(device="cpu"))


def test_tower_cost_formula_updated() -> None:
    model = make_model()
    cfg = Config(
        C=200,
        roof="full",
        extra_area=0,
        extra_x=0.0,
        extra_y=0.0,
        catch_tank=1500,
        storage_vol_m3=10,
        x=25.0,
        y=25.0,
        tower_h=12,
        pump="B",
        filters=(1,),
        filter_loc="up",
        uv=40,
        chem="chlorine",
        power="diesel",
        panel_model=None,
        panel_qty=0,
        batt_qty=2,
        np_frac=0.0,
        np_threshold_l=0.0,
    )
    extra_distance = model.extra_distance(cfg)
    length = model.distance_3d(cfg.x, cfg.y, cfg.tower_h)
    capital, _, _ = compute_capital_and_static_terms(cfg, extra_distance, length)
    expected_tower = 25 * cfg.storage_vol_m3**1.6 + 150 * cfg.tower_h**1.8
    # remove tower by recomputing with tower_h=0
    cfg0 = Config(**{**cfg.__dict__, "tower_h": 0})
    length0 = model.distance_3d(cfg0.x, cfg0.y, cfg0.tower_h)
    capital0, _, _ = compute_capital_and_static_terms(cfg0, extra_distance, length0)
    observed_tower = capital - capital0 - 40 * (2.0 * (length - length0))
    assert abs(observed_tower - expected_tower) < 1e-6


def test_reliability_annualized_over_active_days() -> None:
    model = make_model()
    cfg = Config(
        C=125,
        roof="full",
        extra_area=0,
        extra_x=0.0,
        extra_y=0.0,
        catch_tank=10000,
        storage_vol_m3=50,
        x=25.0,
        y=25.0,
        tower_h=5,
        pump="A",
        filters=(1,),
        filter_loc="up",
        uv=50,
        chem="chlorine",
        power="diesel",
        panel_model=None,
        panel_qty=0,
        batt_qty=2,
        np_frac=0.0,
        np_threshold_l=0.0,
    )
    rain = [50.0] * (365 * 5)
    result = model.simulate(cfg, rain, cf_e=21075.0, sat_noise=[0.0] * 8)
    assert abs(result["R"] - 365.0) < 1e-9


def test_np_threshold_is_absolute_capacity() -> None:
    model = make_model()
    base_cfg = Config(
        C=200,
        roof="full",
        extra_area=0,
        extra_x=0.0,
        extra_y=0.0,
        catch_tank=10000,
        storage_vol_m3=1,
        x=25.0,
        y=25.0,
        tower_h=5,
        pump="A",
        filters=(1,),
        filter_loc="up",
        uv=50,
        chem="chlorine",
        power="diesel",
        panel_model=None,
        panel_qty=0,
        batt_qty=2,
        np_frac=0.2,
        np_threshold_l=900.0,
    )
    rain = [1.0] * (365 * 5)
    high_threshold = model.simulate(base_cfg, rain, cf_e=21075.0, sat_noise=[0.0] * 8)
    low_threshold_cfg = Config(**{**base_cfg.__dict__, "np_threshold_l": 100.0})
    low_threshold = model.simulate(low_threshold_cfg, rain, cf_e=21075.0, sat_noise=[0.0] * 8)
    assert high_threshold["sat_total"] != low_threshold["sat_total"]
