"""
Preprocessing pipeline for Kathmandu Rides dataset.
Handles loading, feature engineering, sampling, scaling, and discretization.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(_BASE, "data", "kathmandu_rides.csv")
DATA_DIR = os.path.join(_BASE, "data")

SEED = 42
N_GP = 2000
N_BN = 3000
N_FLC = 5000

WEATHER_SCORE = {
    "clear": 0.0,
    "cloudy": 0.15,
    "light_rain": 0.3,
    "rain": 0.5,
    "heavy_rain": 0.7,
    "monsoon_downpour": 0.85,
}
EVENT_BOOST = {
    "none": 0.0,
    "concert_event": 0.1,
    "political_rally": 0.15,
    "airport_surge": 0.15,
    "festival": 0.2,
    "fuel_shortage": 0.3,
    "monsoon_flooding": 0.45,
    "bandh_strike": 0.5,
    "accident": 0.6,
    "road_closure": 0.7,
}
RIDE_TYPE_ORDER = {"bike": 0, "scooter": 1, "car": 2, "premium_car": 3}
TRAFFIC_ORDER = {"free_flow": 0, "light": 1, "moderate": 2}


def load_raw(nrows=None):
    """Load the raw CSV with parsed timestamps."""
    parse_cols = ["request_timestamp", "pickup_timestamp", "dropoff_timestamp"]
    df = pd.read_csv(
        RAW_PATH,
        nrows=nrows,
        parse_dates=parse_cols,
    )
    return df


def get_basic_eda(df):
    """Return a dict of basic EDA stats for reporting."""
    return {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "ride_status_counts": df["ride_status"].value_counts().to_dict(),
        "traffic_level_counts": df["traffic_level"].value_counts().to_dict(),
        "ride_type_counts": df["ride_type"].value_counts().to_dict(),
        "weather_counts": df["weather_condition"].value_counts().to_dict(),
        "event_flag_counts": df["event_flag"].value_counts().to_dict(),
        "n_unique_pickup_zones": df["pickup_zone"].nunique(),
        "n_unique_dropoff_zones": df["dropoff_zone"].nunique(),
        "null_counts": df.isnull().sum().to_dict(),
        "numeric_summary": df.describe().to_dict(),
        "timestamp_min": str(df["request_timestamp"].min()),
        "timestamp_max": str(df["request_timestamp"].max()),
    }


def engineer_temporal(df):
    """Add cyclic temporal features."""
    df = df.copy()
    dt = df["request_timestamp"]
    hour = dt.dt.hour.astype(float)
    day = dt.dt.dayofweek.astype(float)

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["day_sin"] = np.sin(2 * np.pi * day / 7.0)
    df["day_cos"] = np.cos(2 * np.pi * day / 7.0)
    df["is_weekend"] = (day >= 5).astype(int)
    df["is_peak_hour"] = hour.isin([7, 8, 9, 10, 17, 18, 19, 20]).astype(int)
    df["hour_raw"] = hour
    df["day_raw"] = day

    return df


def engineer_spatial(df):
    """Add spatial features from lat/lng coordinates."""
    df = df.copy()
    df["trip_vector_x"] = df["dropoff_latitude"] - df["pickup_latitude"]
    df["trip_vector_y"] = df["dropoff_longitude"] - df["pickup_longitude"]
    df["trip_direction"] = np.arctan2(df["trip_vector_y"], df["trip_vector_x"])

    duration_hrs = df["actual_duration_minutes"] / 60.0
    df["speed_kmh"] = np.where(
        duration_hrs > 0,
        df["trip_distance_km"] / duration_hrs,
        0.0,
    )
    df["speed_kmh"] = df["speed_kmh"].clip(0, 120)

    return df


def engineer_derived(df):
    """Add derived categorical/binary features."""
    df = df.copy()
    df["weather_binary"] = df["weather_condition"].apply(
        lambda x: 0 if x == "clear" else 1
    )
    df["has_event"] = df["event_flag"].apply(
        lambda x: 0 if x == "none" else 1
    )
    df["surge_log"] = np.log(df["surge_multiplier"].clip(lower=0.5))
    df["wait_time_log"] = np.log(df["estimated_wait_time_minutes"].clip(lower=0) + 1.0)
    df["duration_error"] = df["actual_duration_minutes"] - df["predicted_duration_minutes"]

    df["ride_type_encoded"] = df["ride_type"].map(RIDE_TYPE_ORDER)
    df["traffic_level_encoded"] = df["traffic_level"].map(TRAFFIC_ORDER)
    df["ride_completed"] = (df["ride_status"] == "completed").astype(int)

    # New Pathao-style columns
    if "trip_category" in df.columns:
        df["trip_category_encoded"] = df["trip_category"].map({"ride": 0, "courier": 1})
    if "payment_method" in df.columns:
        df["payment_encoded"] = df["payment_method"].map({"cash": 0, "esewa": 1, "khalti": 2, "card": 3})

    return df


def compute_weather_severity(df):
    """Compute weather severity index [0, 1] from weather + event."""
    df = df.copy()
    w_score = df["weather_condition"].map(WEATHER_SCORE).fillna(0.0)
    e_boost = df["event_flag"].map(EVENT_BOOST).fillna(0.0)
    df["weather_severity"] = (w_score + e_boost).clip(0.0, 1.0)
    return df


def compute_demand_index(df):
    """Compute demand index as normalized ride count per pickup zone per hour."""
    df = df.copy()
    df["hour_bin"] = df["request_timestamp"].dt.hour

    demand_counts = df.groupby(["pickup_zone", "hour_bin"]).size().reset_index(name="ride_count")
    max_demand = demand_counts["ride_count"].max()

    if max_demand > 0:
        demand_counts["demand_index"] = (demand_counts["ride_count"] / max_demand * 100).round(1)
    else:
        demand_counts["demand_index"] = 0.0

    demand_map = demand_counts.set_index(["pickup_zone", "hour_bin"])["demand_index"].to_dict()
    df["demand_index"] = df.apply(
        lambda r: demand_map.get((r["pickup_zone"], int(r["request_timestamp"].hour)), 0.0),
        axis=1,
    )
    return df


def build_zone_groups(df):
    """Assign zone groups: central, suburban, outer based on pickup frequency.

    Uses percentile-based thresholds so it works with any dataset size.
    Top 30% -> central, middle 40% -> suburban, bottom 30% -> outer.
    """
    zone_counts = df["pickup_zone"].value_counts()
    n_zones = len(zone_counts)
    if n_zones < 5:
        sorted_zones = zone_counts.sort_values(ascending=False)
        labels = {}
        for i, (zone, _) in enumerate(sorted_zones.items()):
            if i < max(1, n_zones // 3):
                labels[zone] = "central"
            elif i < max(2, 2 * n_zones // 3):
                labels[zone] = "suburban"
            else:
                labels[zone] = "outer"
        return pd.Series(labels)

    sorted_zones = zone_counts.sort_values(ascending=False)
    n_central = max(1, n_zones // 3)
    n_suburban = max(1, n_zones // 3)
    
    labels = {}
    for i, (zone, _) in enumerate(sorted_zones.items()):
        if i < n_central:
            labels[zone] = "central"
        elif i < n_central + n_suburban:
            labels[zone] = "suburban"
        else:
            labels[zone] = "outer"
    return pd.Series(labels)


def discretize_for_bn(df):
    """Discretize numeric variables into bins for Bayesian Network."""
    df = df.copy()

    df["surge_bin"] = pd.cut(
        df["surge_multiplier"],
        bins=[0, 1.0, 1.5, float("inf")],
        labels=["low", "medium", "high"],
    )

    df["hour_bin_disc"] = pd.cut(
        df["hour_raw"],
        bins=[-1, 5, 11, 17, 23],
        labels=["night", "morning", "afternoon", "evening"],
    )

    df["day_type"] = df["is_weekend"].map({0: "weekday", 1: "weekend"})

    df["duration_bin"] = pd.cut(
        df["actual_duration_minutes"],
        bins=[-1, 10, 30, float("inf")],
        labels=["short", "medium", "long"],
    )

    df["ride_type_bin"] = df["ride_type"].apply(
        lambda x: "bike_scooter" if x in ["bike", "scooter"] else ("premium" if x == "premium_car" else "car")
    )

    return df


def sample_and_split(df, target_col, n=N_GP, stratify=True):
    """Sample N rows with stratified split into train/val/test (70/15/15)."""
    # Edge case: if n >= len(df), use all data
    if n >= len(df):
        n_effective = len(df)
        df_sample = df.copy()
    elif stratify and target_col in df.columns:
        df_sample, _ = train_test_split(
            df, train_size=n, stratify=df[target_col], random_state=SEED
        )
    else:
        df_sample = df.sample(n=n, random_state=SEED)

    train, temp = train_test_split(
        df_sample, test_size=0.30, stratify=df_sample[target_col], random_state=SEED
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp[target_col], random_state=SEED
    )

    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
        "full": df_sample.reset_index(drop=True),
    }


def scale_features(splits, feature_cols, scaler=None):
    """Fit StandardScaler on train, transform all splits. Returns dict of arrays."""
    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(splits["train"][feature_cols])

    result = {}
    for key in ["train", "val", "test", "full"]:
        if key in splits:
            X = splits[key][feature_cols].values
            result[f"X_{key}"] = scaler.transform(X)
            result[f"y_{key}"] = splits[key]["target_col"].values if "target_col" in splits else None

    return result, scaler


def run_full_pipeline():
    """Execute the complete Phase 1 preprocessing pipeline."""
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 70)
    print("PHASE 1: Data Preparation & Exploration")
    print("=" * 70)

    # ── Load ──
    print("\n[1/9] Loading dataset...")
    df = load_raw()
    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")

    # ── EDA ──
    print("\n[2/9] Basic EDA...")
    eda = get_basic_eda(df)
    for k, v in eda.items():
        if isinstance(v, dict):
            continue
        print(f"  {k}: {v}")
    print(f"  Traffic levels: {eda['traffic_level_counts']}")
    print(f"  Ride statuses:  {eda['ride_status_counts']}")

    # ── Feature Engineering ──
    print("\n[3/9] Feature engineering (temporal, spatial, derived)...")
    df = engineer_temporal(df)
    df = engineer_spatial(df)
    df = engineer_derived(df)
    print(f"  Columns after engineering: {len(df.columns)}")

    # ── Weather severity + Demand index ──
    print("\n[4/9] Computing weather severity and demand indices...")
    df = compute_weather_severity(df)
    df = compute_demand_index(df)
    print(f"  Weather severity range: [{df['weather_severity'].min():.2f}, {df['weather_severity'].max():.2f}]")
    print(f"  Demand index range:     [{df['demand_index'].min():.1f}, {df['demand_index'].max():.1f}]")

    # ── Zone groups ──
    print("\n[5/9] Building zone groups...")
    zone_groups = build_zone_groups(df)
    df["zone_group"] = df["pickup_zone"].map(zone_groups)
    print(f"  Zone groups: {zone_groups.value_counts().to_dict()}")

    # ── Define feature sets ──
    base_num_features = [
        "hour_sin", "hour_cos", "day_sin", "day_cos",
        "is_weekend", "is_peak_hour",
        "trip_distance_km", "trip_vector_x", "trip_vector_y",
        "estimated_wait_time_minutes", "surge_log", "wait_time_log",
    ]
    cat_features = ["ride_type_encoded", "weather_binary", "has_event"]
    gp_reg_features = base_num_features + cat_features

    gp_cls_features = base_num_features + cat_features

    # ── Target for regression: actual_duration_minutes ──
    reg_target = "actual_duration_minutes"

    # ── GP Regression Sampling ──
    print(f"\n[6/9] Stratified sampling: {N_GP} rows for GP Regression...")
    # Filter rows where duration > 0 and ride is completed
    df_reg = df[df["actual_duration_minutes"] > 0].copy()

    if len(df_reg) < N_GP:
        N_GP_use = len(df_reg)
        print(f"  Adjusted sample size to {N_GP_use} (available with duration > 0)")
    else:
        N_GP_use = min(N_GP, len(df_reg))

    reg_splits = sample_and_split(df_reg, target_col="traffic_level_encoded", n=N_GP_use)
    X_reg_train = reg_splits["train"][gp_reg_features].values
    y_reg_train = reg_splits["train"][reg_target].values

    reg_scaler = StandardScaler()
    reg_scaler.fit(X_reg_train)

    for split_name in ["train", "val", "test"]:
        X = reg_scaler.transform(reg_splits[split_name][gp_reg_features].values)
        y = reg_splits[split_name][reg_target].values
        reg_splits[f"{split_name}_X"] = X
        reg_splits[f"{split_name}_y"] = y

    reg_splits["scaler"] = reg_scaler
    reg_splits["feature_names"] = gp_reg_features
    reg_splits["target"] = reg_target

    print(f"  Train: {len(reg_splits['train']):,}  |  Val: {len(reg_splits['val']):,}  |  Test: {len(reg_splits['test']):,}")
    print(f"  Features: {len(gp_reg_features)}")

    # ── GP Classification Sampling ──
    print(f"\n[7/9] Stratified sampling: {N_GP} rows for GP Classification...")
    if len(df) < N_GP:
        N_GP_cls = len(df)
    else:
        N_GP_cls = N_GP
    cls_splits = sample_and_split(df, target_col="traffic_level_encoded", n=N_GP_cls)
    X_cls_train = cls_splits["train"][gp_cls_features].values

    cls_scaler = StandardScaler()
    cls_scaler.fit(X_cls_train)

    for split_name in ["train", "val", "test"]:
        X = cls_scaler.transform(cls_splits[split_name][gp_cls_features].values)
        y = cls_splits[split_name]["traffic_level_encoded"].values
        cls_splits[f"{split_name}_X"] = X
        cls_splits[f"{split_name}_y"] = y

    cls_splits["scaler"] = cls_scaler
    cls_splits["feature_names"] = gp_cls_features
    cls_splits["target"] = "traffic_level_encoded"

    for split_name in ["train", "val", "test"]:
        counts = pd.Series(cls_splits[f"{split_name}_y"]).value_counts().sort_index().to_dict()
        print(f"  {split_name.capitalize()}: {len(cls_splits[split_name]):,} rows, class dist: {counts}")

    # ── Bayesian Network Sampling + Discretization ──
    print(f"\n[8/9] Sampling and discretizing {N_BN} rows for Bayesian Network...")
    if len(df) < N_BN:
        N_BN_use = len(df)
        if N_BN_use < 100:
            print(f"  WARNING: Only {N_BN_use} rows available for BN (minimum 100 recommended)")
            N_BN_use = min(N_BN_use, len(df))
    else:
        N_BN_use = N_BN
    bn_splits = sample_and_split(df, target_col="traffic_level_encoded", n=N_BN_use)
    for split_name in ["train", "val", "test", "full"]:
        df_disc = discretize_for_bn(bn_splits[split_name])
        bn_splits[split_name] = df_disc

    bn_columns = [
        "traffic_level", "weather_binary", "has_event",
        "surge_bin", "hour_bin_disc", "day_type",
        "zone_group", "ride_type_bin", "ride_status", "duration_bin",
    ]

    print(f"  BN nodes: {bn_columns}")
    print(f"  Train: {len(bn_splits['train']):,}  |  Val: {len(bn_splits['val']):,}  |  Test: {len(bn_splits['test']):,}")

    # ── FLC Data Sampling ──
    print(f"\n[9/9] Sampling {N_FLC} rows for FLC demand data...")
    if len(df) < N_FLC:
        N_FLC_use = len(df)
        if N_FLC_use < 100:
            print(f"  WARNING: Only {N_FLC_use} rows available for FLC")
    else:
        N_FLC_use = N_FLC
    flc_df = df.sample(n=N_FLC_use, random_state=SEED).reset_index(drop=True)

    flc_cols = [
        "traffic_level_encoded", "traffic_level",
        "weather_severity", "demand_index",
        "surge_multiplier", "surge_log",
        "weather_condition", "event_flag",
        "pickup_zone", "hour_raw", "zone_group",
        "actual_duration_minutes", "trip_distance_km",
    ]

    print(f"  FLC sample: {len(flc_df):,} rows")

    # ── Save all processed datasets ──
    print("\n" + "=" * 70)
    print("Saving processed datasets...")

    for split_name in ["train", "val", "test"]:
        out = reg_splits[split_name][gp_reg_features + [reg_target]].copy()
        out_path = os.path.join(DATA_DIR, f"gp_regression_{split_name}.csv")
        out.to_csv(out_path, index=False)
        print(f"  {out_path}")

    for split_name in ["train", "val", "test"]:
        out = cls_splits[split_name][gp_cls_features + ["traffic_level_encoded"]].copy()
        out_path = os.path.join(DATA_DIR, f"gp_classification_{split_name}.csv")
        out.to_csv(out_path, index=False)
        print(f"  {out_path}")

    for split_name in ["train", "val", "test"]:
        out = bn_splits[split_name][bn_columns].copy()
        out_path = os.path.join(DATA_DIR, f"bn_{split_name}.csv")
        out.to_csv(out_path, index=False)
        print(f"  {out_path}")

    flc_df[flc_cols].to_csv(
        os.path.join(DATA_DIR, "flc_data.csv"), index=False
    )
    print(f"  {os.path.join(DATA_DIR, 'flc_data.csv')}")

    # Save zone groups
    zone_groups.to_frame("zone_group").to_csv(
        os.path.join(DATA_DIR, "zone_groups.csv")
    )
    print(f"  {os.path.join(DATA_DIR, 'zone_groups.csv')}")

    # ── Return pipeline artifacts ──
    artifacts = {
        "eda": eda,
        "reg_splits": reg_splits,
        "cls_splits": cls_splits,
        "bn_splits": bn_splits,
        "bn_columns": bn_columns,
        "flc_df": flc_df,
        "zone_groups": zone_groups,
        "gp_reg_features": gp_reg_features,
        "gp_cls_features": gp_cls_features,
        "reg_target": reg_target,
    }

    print("\n" + "=" * 70)
    print("PHASE 1 COMPLETE.")
    print("=" * 70)

    return artifacts


if __name__ == "__main__":
    artifacts = run_full_pipeline()
