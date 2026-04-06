# RWH Monte Carlo Optimizer

A complete Python multi-file project refactored from a single-file script.

## Implemented Changes

- Reliability now counts only active days after `Consumption Enabled` is enabled, and is annualized by `365 / active_days`.
- Tower cost formula updated to `25 * V^1.6 + 150 * h^1.8`.
- Non-potable water threshold changed from capacity ratio to **absolute capacity (L)**.
- Performance optimizations added:
  - CPU: Caching, NumPy aggregation, Numba JIT core simulation, batch scenario generation.
  - GPU: If CUDA is available, PyTorch is used to batch generate weather perturbations and random parameters on GPU; without GPU it automatically falls back to CPU.
- Increased search domain sampling density, while location coordinates strictly maintain 5 m grid resolution.
- Refactored into a maintainable multi-file project with accompanying tests and demo data generation scripts.

## Running

```bash
python -m rwh_opt.cli --preset demo --output-dir ./out
```

Using real weather Excel file:

```bash
python -m rwh_opt.cli --weather-xlsx ./Module7_Weather_Data_All_Stations.xlsx --preset dense --output-dir ./out
```

## Presets

- `demo`: Very small search budget for quick verification.
- `medium`: Medium search budget.
- `dense`: Higher sampling density suitable for formal searches.

## Output

- `best_config_summary.csv`
- `search_results.csv`
- `best_topography.png`
- `theoretical_satisfaction_contour.png`
- `demo_weather.xlsx` (generated if no real weather file is provided)

## Testing

```bash
pytest
```
