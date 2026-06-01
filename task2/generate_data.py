#!/usr/bin/env python3
"""
Smart Home Assistive Care — Synthetic Dataset Generator

Generates realistic environmental sensor data for a disabled resident's
living room, with ideal comfort targets computed from domain heuristics.

Sensors:
  - Temperature [°C]      : seasonal + diurnal variation with noise
  - Light Level [lux]     : daylight sinusoid with cloud attenuation
  - Humidity [%]          : correlated with temperature and season
  - Motion Detected [0/1] : activity sensor (more during day)
  - Time of Day [h]       : 0-24 sampling
  - Day of Year [1-365]   : for seasonal patterns
  - Season [categorical]  : winter/spring/summer/autumn

Target outputs (ideal comfort setpoints):
  - Heater [0-100%]       : ON when cold, OFF when comfortable
  - Fan [0-100%]          : ON when hot, OFF when comfortable
  - Light Brightness [%]  : based on ambient lux + time preference

Usage:
  python generate_data.py --n 1000 --seed 42
"""

import os
import argparse
import numpy as np
import pandas as pd

# ── Constants ──────────────────────────────────────────────────
SEASONS = {
    "winter":  [335, 365, 1, 59],    # Dec-Feb
    "spring":  [60, 151],            # Mar-May
    "summer":  [152, 243],           # Jun-Aug
    "autumn":  [244, 334],           # Sep-Nov
}

SEASON_BASE_TEMP = {"winter": 14, "spring": 20, "summer": 28, "autumn": 22}
SEASON_TEMP_RANGE = {"winter": 8, "spring": 10, "summer": 8, "autumn": 10}
SEASON_HUMIDITY = {"winter": 55, "spring": 60, "summer": 75, "autumn": 65}
SEASON_DAYLIGHT_PEAK = {"winter": 300, "spring": 600, "summer": 900, "autumn": 500}
SEASON_DAYLIGHT_HOURS = {"winter": 10, "spring": 13, "summer": 15, "autumn": 12}
SEASON_CLOUD_PROB = {"winter": 0.4, "spring": 0.3, "summer": 0.5, "autumn": 0.35}


def get_season(day_of_year):
    for season, bounds in SEASONS.items():
        if len(bounds) == 4:
            if (bounds[0] <= day_of_year <= bounds[1]) or (bounds[2] <= day_of_year <= bounds[3]):
                return season
        else:
            if bounds[0] <= day_of_year <= bounds[1]:
                return season
    return "spring"


def compute_temperature(day_of_year, hour, rng):
    """Generate realistic room temperature with seasonal + diurnal variation."""
    season = get_season(day_of_year)
    base = SEASON_BASE_TEMP[season]
    amp = SEASON_TEMP_RANGE[season]

    # Diurnal: warmest at 14:00, coolest at 04:00
    diurnal = amp * np.sin(2 * np.pi * (hour - 10) / 24)

    # Seasonal modulation (stronger in winter/summer)
    seasonal = 3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)

    # Random room perturbations (drafts, window, occupancy)
    noise = rng.normal(0, 1.5)

    temp = base + diurnal + seasonal + noise
    return np.clip(temp, 8, 38)


def compute_light_level(day_of_year, hour, rng):
    """Generate realistic ambient light (lux) with daylight curve and cloud cover."""
    season = get_season(day_of_year)
    peak = SEASON_DAYLIGHT_PEAK[season]
    daylight_hours = SEASON_DAYLIGHT_HOURS[season]
    sunrise = 12 - daylight_hours / 2
    sunset = 12 + daylight_hours / 2

    # Outside the daylight window, base lux is near-zero
    if hour < sunrise or hour > sunset:
        base_lux = rng.uniform(0, 10)  # Moonlight / street lights
    else:
        # Daylight sinusoid peaking at noon
        fraction = (hour - sunrise) / (sunset - sunrise)
        base_lux = peak * np.sin(np.pi * fraction)

        # Cloud attenuation (random)
        if rng.random() < SEASON_CLOUD_PROB[season]:
            cloud_factor = rng.uniform(0.1, 0.6)
            base_lux *= cloud_factor

    # Sensor noise
    noise = rng.normal(0, max(5, base_lux * 0.05))
    return np.clip(base_lux + noise, 0, 1000)


def compute_humidity(day_of_year, hour, temperature, rng):
    """Generate humidity correlated with temperature and season."""
    season = get_season(day_of_year)
    base = SEASON_HUMIDITY[season]

    # Inverse correlation with temperature (hotter = drier indoors in summer if AC, humid in monsoon)
    if season == "summer":
        temp_factor = (temperature - 28) * 2  # humid summer
    else:
        temp_factor = -(temperature - SEASON_BASE_TEMP[season]) * 1.5  # drier when heating

    noise = rng.normal(0, 5)
    return np.clip(base + temp_factor + noise, 30, 95)


def compute_motion(hour, rng):
    """Motion sensor: more activity during daytime hours."""
    if 6 <= hour <= 9:       # Morning routine
        prob = 0.8
    elif 10 <= hour <= 16:   # Daytime
        prob = 0.6
    elif 17 <= hour <= 22:   # Evening
        prob = 0.5
    else:                    # Night
        prob = 0.05
    return 1 if rng.random() < prob else 0


def compute_ideal_outputs(temperature, light_lux, hour):
    """
    Compute ideal comfort targets using domain heuristics.
    These match the FLC rule base design from task2.md.
    """
    # ── Heater ──
    if temperature < 15:
        heater = 85    # Cold → High
    elif temperature < 19:
        heater = 45    # Cool → Low
    else:
        heater = 0     # Comfortable/Warm/Hot → Off

    # ── Fan ──
    if temperature > 30:
        fan = 85       # Hot → High
    elif temperature > 24:
        fan = 45       # Warm → Low
    else:
        fan = 0        # Comfortable/Cool/Cold → Off

    # ── Light Brightness ──
    is_night = (hour < 6 or hour > 20)
    is_evening = (18 <= hour <= 22)

    if light_lux < 120:           # Dark
        if is_night:
            light = 30             # Dim (safety light)
        else:
            light = 90             # Bright (compensate darkness)
    elif light_lux < 350:          # Dim
        if is_night:
            light = 5              # Off
        elif is_evening:
            light = 55             # Medium (cozy evening)
        else:
            light = 55             # Medium (supplement)
    else:                          # Bright ambient
        if is_evening:
            light = 30             # Dim (mood lighting)
        else:
            light = 5              # Off (ambient sufficient)

    return heater, fan, light


def generate_dataset(n_samples=1000, seed=42):
    """Generate the complete smart home dataset."""
    rng = np.random.RandomState(seed)

    day_of_year = rng.randint(1, 366, size=n_samples)
    hour = rng.uniform(0, 24, size=n_samples)
    season = [get_season(d) for d in day_of_year]

    temperature = np.array([compute_temperature(d, h, rng) for d, h in zip(day_of_year, hour)])
    light_lux = np.array([compute_light_level(d, h, rng) for d, h in zip(day_of_year, hour)])
    humidity = np.array([compute_humidity(d, h, t, rng) for d, h, t in zip(day_of_year, hour, temperature)])
    motion = np.array([compute_motion(h, rng) for h in hour])

    ideal = np.array([compute_ideal_outputs(t, l, h) for t, l, h in zip(temperature, light_lux, hour)])
    ideal_heater = ideal[:, 0]
    ideal_fan = ideal[:, 1]
    ideal_light = ideal[:, 2]

    # Hour bins for readability
    hour_bin = ["night" if h < 6 or h > 20 else "day" if h < 18 else "evening" for h in hour]

    df = pd.DataFrame({
        "sample_id": range(1, n_samples + 1),
        "day_of_year": day_of_year,
        "hour": np.round(hour, 2),
        "hour_bin": hour_bin,
        "season": season,
        "temperature_c": np.round(temperature, 1),
        "light_lux": np.round(light_lux, 0).astype(int),
        "humidity_pct": np.round(humidity, 0).astype(int),
        "motion_detected": motion,
        "ideal_heater_pct": ideal_heater,
        "ideal_fan_pct": ideal_fan,
        "ideal_light_pct": ideal_light,
    })

    return df


def print_analysis(df):
    """Print comprehensive dataset analysis."""
    print("\n" + "=" * 60)
    print("SMART HOME DATASET — ANALYSIS")
    print("=" * 60)
    print(f"\nSamples: {len(df)}")

    print("\n─ Season Distribution ─")
    print(df["season"].value_counts().to_string())

    print("\n─ Hour Bin Distribution ─")
    print(df["hour_bin"].value_counts().to_string())

    print("\n─ Motion Activity ─")
    active_pct = df["motion_detected"].mean() * 100
    print(f"  Active: {active_pct:.1f}%")

    print("\n─ Temperature (°C) ─")
    print(f"  Mean: {df['temperature_c'].mean():.1f}  |  Std: {df['temperature_c'].std():.1f}")
    print(f"  Min:  {df['temperature_c'].min():.1f}  |  Max:  {df['temperature_c'].max():.1f}")
    print(f"  Q25:  {df['temperature_c'].quantile(0.25):.1f}  |  Q50: {df['temperature_c'].quantile(0.5):.1f}  |  Q75: {df['temperature_c'].quantile(0.75):.1f}")

    print("\n─ Light Level (lux) ─")
    print(f"  Mean: {df['light_lux'].mean():.0f}  |  Std: {df['light_lux'].std():.0f}")
    print(f"  Min:  {df['light_lux'].min():.0f}  |  Max:  {df['light_lux'].max():.0f}")

    print("\n─ Humidity (%) ─")
    print(f"  Mean: {df['humidity_pct'].mean():.0f}  |  Std: {df['humidity_pct'].std():.0f}")

    print("\n─ Ideal Outputs ─")
    for col in ["ideal_heater_pct", "ideal_fan_pct", "ideal_light_pct"]:
        label = col.replace("ideal_", "").replace("_pct", "")
        non_zero = (df[col] > 0).mean() * 100
        print(f"  {label}: mean={df[col].mean():.0f}%, "
              f"active={non_zero:.0f}%, "
              f"max={df[col].max():.0f}%")

    print("\n─ Temperature by Season ─")
    print(df.groupby("season")["temperature_c"].agg(["mean", "std", "min", "max"]).round(1).to_string())

    print("\n─ Light by Hour Bin ─")
    print(df.groupby("hour_bin")["light_lux"].agg(["mean", "std"]).round(0).to_string())

    print("\n─ Heater Activation by Temperature Range ─")
    bins = [0, 15, 19, 24, 30, 40]
    labels = ["<15 (Cold)", "15-19 (Cool)", "19-24 (Comf)", "24-30 (Warm)", ">30 (Hot)"]
    df["temp_range"] = pd.cut(df["temperature_c"], bins=bins, labels=labels)
    print(df.groupby("temp_range")["ideal_heater_pct"].agg(["mean", "count"]).round(0).to_string())

    print("\n─ Fan Activation by Temperature Range ─")
    print(df.groupby("temp_range")["ideal_fan_pct"].agg(["mean", "count"]).round(0).to_string())

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Generate smart home dataset")
    parser.add_argument("--n", type=int, default=1000, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    args = parser.parse_args()

    df = generate_dataset(n_samples=args.n, seed=args.seed)
    print_analysis(df)

    # Save
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(outdir, exist_ok=True)
    outpath = args.output or os.path.join(outdir, "smart_home_data.csv")
    df.to_csv(outpath, index=False)
    print(f"\nSaved: {outpath}")
    print(f"Rows: {len(df)}  |  Columns: {len(df.columns)}")
    print(f"Size:  {os.path.getsize(outpath) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
