from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .accel import capabilities
from .model import Model
from .optimizer import monte_carlo_optimize
from .plotting import make_plots
from .schema import Config, MonteCarloSearchSpec, RuntimeOptions
from .topo import parse_topography
from .weather import generate_demo_weather_workbook, load_weather_xlsx


def build_spec(preset: str) -> MonteCarloSearchSpec:
    if preset == "demo":
        return MonteCarloSearchSpec(
            global_samples=180,
            elite_keep=18,
            local_rounds=2,
            local_children_per_round=80,
            explore_scenarios=4,
            refine_scenarios=8,
            final_scenarios=16,
            final_keep=8,
            contour_scenarios=2,
        )
    if preset == "medium":
        return MonteCarloSearchSpec(
            global_samples=1800,
            elite_keep=48,
            local_rounds=3,
            local_children_per_round=700,
            explore_scenarios=8,
            refine_scenarios=20,
            final_scenarios=64,
            final_keep=16,
            contour_scenarios=2,
        )
    if preset == "dense":
        return MonteCarloSearchSpec(
            global_samples=7000,
            elite_keep=80,
            local_rounds=3,
            local_children_per_round=3200,
            explore_scenarios=24,
            refine_scenarios=80,
            final_scenarios=320,
            final_keep=24,
            contour_scenarios=2,
        )
    raise ValueError(f"Unknown preset: {preset}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RWH Monte Carlo optimizer")
    parser.add_argument("--weather-xlsx", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("out"))
    parser.add_argument("--preset", choices=["demo", "medium", "dense"], default="demo")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--seed", type=int, default=20260405)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    weather_xlsx = args.weather_xlsx
    if weather_xlsx is None:
        weather_xlsx = out_dir / "demo_weather.xlsx"
        generate_demo_weather_workbook(weather_xlsx)

    weather = load_weather_xlsx(weather_xlsx)
    xs, ys, z = parse_topography()
    runtime = RuntimeOptions(device=args.device)
    model = Model(weather, xs, ys, z, runtime=runtime)
    spec = build_spec(args.preset)

    search_df, theoretical_best, reliability_best = monte_carlo_optimize(model, spec=spec, seed=args.seed)

    theoretical_cfg = Config(**{k: theoretical_best[k] for k in Config.__dataclass_fields__.keys()})
    reliability_cfg = Config(**{k: reliability_best[k] for k in Config.__dataclass_fields__.keys()})

    theoretical_eval = model.evaluate(theoretical_cfg, n_scen=spec.final_scenarios, base_seed=41_000)
    reliability_eval = model.evaluate(reliability_cfg, n_scen=spec.final_scenarios, base_seed=41_500)

    out = pd.DataFrame(
        [
            {"label": "mc_theoretical_best", **asdict(theoretical_cfg), **theoretical_eval},
            {"label": "mc_reliability_best", **asdict(reliability_cfg), **reliability_eval},
        ]
    )
    out.to_csv(out_dir / "best_config_summary.csv", index=False)
    search_df.to_csv(out_dir / "search_results.csv", index=False)

    make_plots(model, theoretical_cfg, out_dir / "theoretical_satisfaction_contour.png", out_dir / "best_topography.png", contour_scenarios=spec.contour_scenarios)

    print("Capabilities:", capabilities())
    print("Weather workbook:", weather_xlsx)
    print("Monte Carlo theoretical best")
    print(out.iloc[0].to_dict())
    print("\nMonte Carlo reliability-first best")
    print(out.iloc[1].to_dict())


if __name__ == "__main__":
    main()
