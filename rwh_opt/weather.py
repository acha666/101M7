from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .constants import CF_EXP_MEAN, CF_EXP_SIGMA, MONTH_INDEX

OFFICIAL_SHEETS = ("Station 1 - 2014", "Station 1 - 2015", "Station 2 - 2015", "Station 3 - 2013")


def load_weather_xlsx(xlsx_path: Path) -> dict[str, np.ndarray]:
    sheets = pd.ExcelFile(xlsx_path).sheet_names
    data: dict[str, np.ndarray] = {}
    for sheet in sheets:
        df = pd.read_excel(xlsx_path, sheet_name=sheet, header=None)
        df = df.iloc[10:, :2].copy()
        df.columns = ["date", "rain_mm"]
        # Try common date formats to avoid dateutil fallback warning
        date_value = None
        for d in df["date"]:
            if pd.notna(d):
                date_value = d
                break
        
        if date_value is not None and isinstance(date_value, str):
            # Try common date formats
            for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y"]:
                try:
                    df["date"] = pd.to_datetime(df["date"], format=fmt, errors="coerce")
                    if df["date"].notna().any():
                        break
                except (ValueError, TypeError):
                    continue
        else:
            # If not a string, pandas will handle it (e.g., Excel serial dates)
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"].notna()].copy()
        df["rain_mm"] = pd.to_numeric(df["rain_mm"], errors="coerce").fillna(0.0)
        arr = df["rain_mm"].to_numpy(dtype=np.float64)
        if len(arr) != 365:
            raise ValueError(f"Sheet {sheet!r} does not contain 365 daily rainfall values after parsing")
        data[sheet] = arr
    missing = [name for name in OFFICIAL_SHEETS if name not in data]
    if missing:
        raise ValueError(f"Missing expected weather sheets: {missing}")
    return data


def _make_demo_year(seed: int, wet_scale: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.gamma(shape=1.2, scale=4.0, size=365)
    seasonal = np.array([1.55 if m in [1, 2, 11, 12] else 0.85 if m in [6, 7, 8] else 1.0 for m in MONTH_INDEX], dtype=np.float64)
    pulses = (rng.random(365) < 0.11).astype(np.float64) * rng.uniform(8.0, 28.0, size=365)
    out = np.clip((base + pulses) * seasonal * wet_scale, 0.0, None)
    return out.astype(np.float64)


def generate_demo_weather() -> dict[str, np.ndarray]:
    return {
        "Station 1 - 2014": _make_demo_year(101, 1.00),
        "Station 1 - 2015": _make_demo_year(102, 0.94),
        "Station 2 - 2015": _make_demo_year(103, 1.08),
        "Station 3 - 2013": _make_demo_year(104, 0.88),
    }


def generate_demo_weather_workbook(path: Path) -> Path:
    data = generate_demo_weather()
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for year_idx, (sheet, arr) in enumerate(data.items()):
            dates = pd.date_range(f"201{year_idx + 1}-01-01", periods=365, freq="D")
            out = pd.DataFrame({0: [pd.NaT] * 10 + list(dates), 1: [np.nan] * 10 + list(arr)})
            out.to_excel(writer, sheet_name=sheet, header=False, index=False)
    return path


def sample_weather_batch_numpy(
    weather_years: list[np.ndarray],
    weather_weights: np.ndarray,
    n_scenarios: int,
    years: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base_years = np.stack(weather_years, axis=0)
    n_sources = base_years.shape[0]
    year_choices = rng.choice(n_sources, size=(n_scenarios, years), p=weather_weights)
    month_mult = np.clip(rng.normal(1.0, 0.12, size=(n_scenarios, years, 12)), 0.7, 1.3)
    daily_mult = np.clip(rng.normal(1.0, 0.08, size=(n_scenarios, years, 365)), 0.6, 1.4)
    rain = np.empty((n_scenarios, years * 365), dtype=np.float64)
    for s in range(n_scenarios):
        for y in range(years):
            base = base_years[year_choices[s, y]]
            start = y * 365
            rain[s, start : start + 365] = base * month_mult[s, y, MONTH_INDEX - 1] * daily_mult[s, y]
    cf_e = rng.normal(CF_EXP_MEAN, CF_EXP_SIGMA, size=n_scenarios).astype(np.float64)
    sat_noise = rng.normal(0.0, 0.015, size=(n_scenarios, 8)).astype(np.float64)
    return rain, cf_e, sat_noise


def sample_weather_batch_torch(
    weather_years: list[np.ndarray],
    weather_weights: np.ndarray,
    n_scenarios: int,
    years: int,
    seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for torch GPU weather sampling")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    base_years = torch.tensor(np.stack(weather_years, axis=0), dtype=torch.float64, device=device)
    weights = torch.tensor(weather_weights, dtype=torch.float64, device=device)
    choices = torch.multinomial(weights, n_scenarios * years, replacement=True, generator=gen).reshape(n_scenarios, years)
    month_mult = torch.clamp(torch.normal(1.0, 0.12, size=(n_scenarios, years, 12), generator=gen, device=device, dtype=torch.float64), 0.7, 1.3)
    daily_mult = torch.clamp(torch.normal(1.0, 0.08, size=(n_scenarios, years, 365), generator=gen, device=device, dtype=torch.float64), 0.6, 1.4)
    month_idx = torch.tensor(MONTH_INDEX - 1, dtype=torch.long, device=device)
    rain = torch.empty((n_scenarios, years * 365), dtype=torch.float64, device=device)
    for y in range(years):
        base = base_years[choices[:, y]]
        rain[:, y * 365 : (y + 1) * 365] = base * month_mult[:, y][:, month_idx] * daily_mult[:, y]
    cf_e = torch.normal(CF_EXP_MEAN, CF_EXP_SIGMA, size=(n_scenarios,), generator=gen, device=device, dtype=torch.float64)
    sat_noise = torch.normal(0.0, 0.015, size=(n_scenarios, 8), generator=gen, device=device, dtype=torch.float64)
    return rain.cpu().numpy(), cf_e.cpu().numpy(), sat_noise.cpu().numpy()
