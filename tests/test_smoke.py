from __future__ import annotations

from pathlib import Path

from rwh_opt.model import Model
from rwh_opt.optimizer import monte_carlo_optimize
from rwh_opt.schema import RuntimeOptions
from rwh_opt.topo import parse_topography
from rwh_opt.weather import generate_demo_weather
from rwh_opt.cli import build_spec


def test_small_optimizer_smoke() -> None:
    weather = generate_demo_weather()
    xs, ys, z = parse_topography()
    model = Model(weather, xs, ys, z, runtime=RuntimeOptions(device="cpu"))
    spec = build_spec("demo")
    search_df, theoretical_best, reliable_best = monte_carlo_optimize(model, spec, seed=123)
    assert len(search_df) > 0
    assert "mean_sat" in search_df.columns
    assert theoretical_best["mean_sat"] >= 0.0
    assert reliable_best["pass_rate"] >= 0.0
