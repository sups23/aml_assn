#!/usr/bin/env python
"""
Realistic synthetic Kathmandu rides data generator.

Key improvements over original data:
  1. 40+ pickup/dropoff zones with realistic spatial spread across Kathmandu Valley
  2. All 6 weather conditions with seasonally-aware probabilities
  3. All 10 event types with realistic base rates
  4. Traffic levels that vary by time-of-day and zone (non-linear)
  5. Duration = base_speed * distance + congestion_noise + driver_variance + measurement_error
  6. Surge multiplier driven by demand/supply imbalance + weather + events
  7. Realistic ride status distribution with weather/surge dependency
  8. SMOTE-like interpolation for minority class enrichment

Usage:
    python generate.py --n 5000                # Generate 5000 rows (test mode)
    python generate.py --n 1000000             # Generate 1M rows (replace full dataset)
    python generate.py --n 5000 --seed 42      # Reproducible
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ── Constants ──────────────────────────────────────────────────────────────────
_SEED = 42
_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kathmandu_rides.csv")

# ── Kathmandu Valley Zones (40 zones with realistic lat/lng centroids) ────────
# Coordinates cover the actual Kathmandu Valley region: ~27.58-27.82, 85.25-85.45
KATHMANDU_ZONES = {
    # Central Kathmandu (dense urban)
    "Thamel":                 (27.714, 85.310),
    "Durbar Marg":            (27.712, 85.315),
    "Asan":                   (27.708, 85.312),
    "New Road":               (27.703, 85.312),
    "Tripureshwor":           (27.694, 85.314),
    "Lazimpat":              (27.720, 85.322),
    "Baneshwor":             (27.695, 85.338),
    "New Baneshwor":         (27.693, 85.338),
    "Old Baneshwor":         (27.691, 85.335),
    "Maharajgunj":           (27.733, 85.335),
    "Boudha":                (27.721, 85.362),
    "Chabahil":              (27.719, 85.345),
    "Sinamangal":            (27.700, 85.353),
    "Pepsicola":             (27.665, 85.365),
    "Koteshwor":             (27.678, 85.353),
    "Satdobato":             (27.660, 85.323),
    "Jawalakhel":            (27.673, 85.316),
    "Pulchowk":              (27.680, 85.318),
    "Patan/Lalitpur":        (27.672, 85.323),
    "Kalanki":               (27.693, 85.290),
    "Kirtipur":              (27.669, 85.276),
    "Balaju":                (27.736, 85.304),
    "Gongabu":               (27.734, 85.315),
    "Samakhushi":            (27.728, 85.314),
    "Basantapur":            (27.704, 85.309),
    "Patan Durbar Square":   (27.672, 85.326),
    "Swayambhunath":         (27.715, 85.290),
    "Pashupatinath":         (27.710, 85.349),
    "Changu Narayan":        (27.715, 85.428),
    "Dakshinkali":           (27.593, 85.266),
    "Sundarijal":            (27.764, 85.419),
    "Budhanilkantha":        (27.780, 85.363),
    "Tokha":                 (27.757, 85.330),
    "Jorpati":               (27.724, 85.375),
    "Sankhu":                (27.742, 85.447),
    "Lubhu":                 (27.638, 85.373),
    "Harisiddhi":            (27.643, 85.332),
    "Godawari":              (27.599, 85.377),
    "Pharping":              (27.583, 85.269),
    "Nagarkot":              (27.703, 85.514),
    # Bhaktapur zone (separate city)
    "Bhaktapur":             (27.671, 85.429),
}

# Zone population weights (approximate based on relative popularity)
ZONE_WEIGHTS = {
    "Thamel": 1.0, "Durbar Marg": 0.7, "Asan": 0.8, "New Road": 0.9,
    "Tripureshwor": 0.7, "Lazimpat": 0.6, "Baneshwor": 0.85, "New Baneshwor": 0.75,
    "Old Baneshwor": 0.65, "Maharajgunj": 0.5, "Boudha": 0.85, "Chabahil": 0.7,
    "Sinamangal": 0.65, "Pepsicola": 0.4, "Koteshwor": 0.75, "Satdobato": 0.7,
    "Jawalakhel": 0.6, "Pulchowk": 0.7, "Patan/Lalitpur": 0.8, "Kalanki": 0.45,
    "Kirtipur": 0.5, "Balaju": 0.55, "Gongabu": 0.6, "Samakhushi": 0.3,
    "Basantapur": 0.5, "Patan Durbar Square": 0.4, "Swayambhunath": 0.35,
    "Pashupatinath": 0.4, "Changu Narayan": 0.15, "Dakshinkali": 0.1,
    "Sundarijal": 0.15, "Budhanilkantha": 0.2, "Tokha": 0.15, "Jorpati": 0.3,
    "Sankhu": 0.1, "Lubhu": 0.15, "Harisiddhi": 0.2, "Godawari": 0.1,
    "Pharping": 0.08, "Nagarkot": 0.12, "Bhaktapur": 0.7,
}

# Zone area types for route-dependent speed penalties
ZONE_AREA_TYPES = {
    "Thamel": "dense_urban", "Durbar Marg": "dense_urban", "Asan": "dense_urban",
    "New Road": "dense_urban", "Tripureshwor": "dense_urban", "Basantapur": "dense_urban",
    "Patan Durbar Square": "dense_urban", "Patan/Lalitpur": "dense_urban",
    "Jawalakhel": "dense_urban", "Pulchowk": "dense_urban",
    "Lazimpat": "urban", "Baneshwor": "urban", "New Baneshwor": "urban",
    "Old Baneshwor": "urban", "Maharajgunj": "urban", "Boudha": "urban",
    "Chabahil": "urban", "Sinamangal": "urban", "Koteshwor": "urban",
    "Satdobato": "urban", "Kalanki": "urban", "Balaju": "urban",
    "Gongabu": "urban", "Samakhushi": "urban", "Bhaktapur": "urban",
    "Jorpati": "urban", "Harisiddhi": "urban",
    "Pepsicola": "suburban", "Kirtipur": "suburban", "Swayambhunath": "suburban",
    "Pashupatinath": "suburban", "Lubhu": "suburban",
    "Nagarkot": "hilly", "Sundarijal": "hilly", "Budhanilkantha": "hilly",
    "Changu Narayan": "hilly", "Godawari": "hilly", "Sankhu": "hilly",
    "Tokha": "hilly",
    "Dakshinkali": "rural", "Pharping": "rural",
}

# Zones on the east side of Bagmati River (river crossings are bottlenecks)
BAGMATI_EAST = {
    "Baneshwor", "New Baneshwor", "Old Baneshwor", "Boudha", "Chabahil",
    "Sinamangal", "Pepsicola", "Koteshwor", "Lubhu", "Harisiddhi",
    "Godawari", "Bhaktapur", "Sankhu", "Jorpati", "Changu Narayan",
}

def get_route_speed_penalty(pickup_zone, dropoff_zone):
    """Return speed penalty multiplier (0-1) based on zone characteristics."""
    pu_type = ZONE_AREA_TYPES[pickup_zone]
    do_type = ZONE_AREA_TYPES[dropoff_zone]
    penalty = 1.0

    if pu_type == "dense_urban" or do_type == "dense_urban":
        penalty *= 0.85
    if pu_type == "hilly" or do_type == "hilly":
        penalty *= 0.70
        if pu_type == "hilly" and do_type == "hilly":
            penalty *= 0.85
    if pu_type == "rural" or do_type == "rural":
        penalty *= 0.65

    pu_east = pickup_zone in BAGMATI_EAST
    do_east = dropoff_zone in BAGMATI_EAST
    if pu_east != do_east:
        penalty *= 0.88

    return penalty


# ── Weather / Event / Ride enums ─────────────────────────────────────────────
WEATHER_CONDITIONS = ["clear", "cloudy", "light_rain", "rain", "heavy_rain", "monsoon_downpour"]
EVENT_FLAGS = ["none", "concert_event", "political_rally", "airport_surge",
               "festival", "fuel_shortage", "monsoon_flooding", "bandh_strike",
               "accident", "road_closure"]
RIDE_TYPES = ["bike", "scooter", "car", "premium_car"]
TRIP_CATEGORIES = ["ride", "courier"]
RIDE_STATUSES = ["completed", "cancelled_by_rider", "cancelled_by_driver",
                 "delayed", "no_driver_available"]
TRAFFIC_LEVELS = ["free_flow", "light", "moderate"]
PAYMENT_METHODS = ["cash", "esewa", "khalti", "card"]
CANCEL_REASONS = ["none", "rider_changed_mind", "supply_shortage",
                  "price_too_high", "weather_safety", "driver_cancelled"]

# ── Season definitions ────────────────────────────────────────────────────────
# Nepal seasons: Winter(Dec-Feb), Pre-monsoon(Mar-May), Monsoon(Jun-Sep), Post-monsoon(Oct-Nov)
def get_season(month):
    if month in [12, 1, 2]: return "winter"
    elif month in [3, 4, 5]: return "pre_monsoon"
    elif month in [6, 7, 8, 9]: return "monsoon"
    else: return "post_monsoon"

# Weather probabilities by season
WEATHER_PROBS_BY_SEASON = {
    "winter":        [0.70, 0.15, 0.08, 0.05, 0.01, 0.01],  # mostly clear
    "pre_monsoon":   [0.50, 0.18, 0.12, 0.10, 0.06, 0.04],
    "monsoon":       [0.10, 0.10, 0.15, 0.20, 0.25, 0.20],  # heavy rain dominant
    "post_monsoon":  [0.55, 0.15, 0.12, 0.10, 0.05, 0.03],
}

# Event probabilities by season
EVENT_PROBS_BY_SEASON = {
    "winter":       [0.88, 0.01, 0.01, 0.02, 0.03, 0.02, 0.01, 0.01, 0.005, 0.005],
    "pre_monsoon":  [0.86, 0.02, 0.02, 0.02, 0.04, 0.01, 0.02, 0.005, 0.005, 0.0],
    "monsoon":      [0.78, 0.01, 0.01, 0.01, 0.03, 0.01, 0.10, 0.02, 0.02, 0.01],
    "post_monsoon": [0.85, 0.02, 0.01, 0.02, 0.06, 0.01, 0.015, 0.01, 0.005, 0.0],
}

# Season months -> month range for date generation
SEASON_RANGES = {
    "winter":       (1, 1, 2),        # Jan-Feb
    "pre_monsoon":  (1, 3, 5),        # Mar-May
    "monsoon":      (1, 6, 9),        # Jun-Sep
    "post_monsoon": (1, 10, 11),      # Oct-Nov
    "winter2":      (1, 12, 12),      # Dec
}

# ── Traffic patterns ──────────────────────────────────────────────────────────
# Traffic level probabilities by hour of day
def traffic_probs_by_hour(hour, weather_cond, has_event):
    """Return [free_flow, light, moderate] probabilities based on time and conditions."""
    # Base traffic: high during rush hours, low at night
    if hour < 6:       # Night (0-5)
        base = [0.75, 0.20, 0.05]
    elif hour < 9:     # Morning rush (6-8)
        base = [0.10, 0.35, 0.55]
    elif hour < 12:    # Late morning (9-11)
        base = [0.30, 0.45, 0.25]
    elif hour < 16:    # Afternoon (12-15)
        base = [0.25, 0.45, 0.30]
    elif hour < 19:    # Evening rush (16-18)
        base = [0.05, 0.25, 0.70]
    elif hour < 22:    # Evening (19-21)
        base = [0.20, 0.45, 0.35]
    else:              # Late night (22-23)
        base = [0.60, 0.30, 0.10]

    # Weather shifts traffic toward worse levels
    weather_shift = {"clear": 0.0, "cloudy": 0.1, "light_rain": 0.2,
                     "rain": 0.3, "heavy_rain": 0.4, "monsoon_downpour": 0.5}
    shift = weather_shift.get(weather_cond, 0.0)

    # Events also increase traffic
    if has_event:
        shift += 0.15

    # Apply shift: reduce free_flow, increase moderate
    f, l, m = base
    f = max(0.0, f - shift * 0.4)
    l = l - shift * 0.1
    m = min(1.0, m + shift * 0.5)
    total = f + l + m
    return [f / total, l / total, m / total]


# ── Helper: add Gaussian noise to coordinates ─────────────────────────────────
def jitter_coordinates(lat, lon, spread=0.003):
    """Add random jitter to simulate real GPS scatter (noise ~300m)."""
    lat += np.random.normal(0, spread)
    lon += np.random.normal(0, spread)
    return lat, lon

# ── Helper: Haversine distance ────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    """Haversine distance in km."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

# ── Main generation function ──────────────────────────────────────────────────
def generate(n_rows=5000, seed=_SEED):
    """Generate realistic synthetic ride data."""
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    zones = list(KATHMANDU_ZONES.keys())
    zone_list = list(KATHMANDU_ZONES.keys())
    weights_arr = np.array([ZONE_WEIGHTS[z] for z in zones])
    weights_arr = weights_arr / weights_arr.sum()

    rows = []
    for i in range(n_rows):
        trip_id = f"TRIP_{i + 1:08d}"
        rider_id = f"RDR_{rng.randint(100000, 999999)}"  # more diverse rider IDs

        # ── Temporal generation ───────────────────────────────────────────
        # Spread across full year with seasonal awareness
        season = rng.choice(
            ["winter", "pre_monsoon", "monsoon", "post_monsoon", "winter2"],
            p=[0.15, 0.25, 0.35, 0.15, 0.10]  # more data in monsoon
        )
        if season == "winter":
            month = rng.randint(1, 3)
        elif season == "pre_monsoon":
            month = rng.randint(3, 6)
        elif season == "monsoon":
            month = rng.randint(6, 10)
        elif season == "post_monsoon":
            month = rng.randint(10, 12)
        else:
            month = 12

        s_key = season if season != "winter2" else "winter"

        # Generate time-of-day with realistic ride distribution
        # More rides during day, fewer at night
        hour_weights = np.array([
            0.3, 0.2, 0.15, 0.1, 0.08, 0.1,     # 0-5: low
            0.8, 1.8, 1.5, 1.0, 1.0, 1.0,        # 6-11: morning peak
            0.9, 1.2, 1.0, 0.8, 1.0, 1.8,         # 12-17: afternoon + evening rush
            1.5, 1.0, 0.8, 0.6, 0.5, 0.4,         # 18-23: decreasing
        ])
        hour_weights = hour_weights / hour_weights.sum()
        hour = rng.randint(0, 24)  # Start with uniform
        # Re-sample using weights (rejection sampling) - simplified: weigh post-selection
        # We'll use actual weighted choice
        hour = rng.choice(24, p=hour_weights)

        minute = rng.randint(0, 60)
        second = rng.randint(0, 60)
        day = rng.randint(1, 29)  # max 28 for all months
        year = 2024
        req_ts = datetime(year, month, day, hour, minute, second)

        # ── Weather + Event ───────────────────────────────────────────────
        w_probs = WEATHER_PROBS_BY_SEASON[s_key]
        weather_cond = rng.choice(WEATHER_CONDITIONS, p=w_probs)

        e_probs = EVENT_PROBS_BY_SEASON[s_key]
        event_flag = rng.choice(EVENT_FLAGS, p=e_probs)
        has_event = (event_flag != "none")

        # ── Shared trip adversity factor (correlated latent) ───────────────
        # Models real-world coupling: when conditions are bad, speed drops,
        # surge rises, wait times increase, and cancellations spike together.
        trip_adversity = rng.beta(2, 5)
        weather_adv = {"clear": 0.0, "cloudy": 0.1, "light_rain": 0.25,
                       "rain": 0.4, "heavy_rain": 0.6, "monsoon_downpour": 0.75}
        event_adv = 0.3 if has_event else 0.0
        condition_floor = min(0.85, weather_adv[weather_cond] + event_adv)
        trip_adversity = max(trip_adversity, condition_floor)

        # ── Trip Category ──────────────────────────────────────────────────
        # Pathao/InDrive: ride (passenger) vs courier (parcel delivery)
        # Courier is more common in Kathmandu (~30% of trips)
        if weather_cond in ["heavy_rain", "monsoon_downpour"]:
            tc_probs = [0.80, 0.20]  # fewer couriers in bad weather
        else:
            tc_probs = [0.65, 0.35]  # ~35% courier trips
        trip_category = rng.choice(TRIP_CATEGORIES, p=tc_probs)

        # ── Ride Type (Vehicle) ─────────────────────────────────────────────
        # Kathmandu reality: bikes/scooters >> cars
        # Pathao/InDrive vehicle distribution:
        #   bike (motorcycle) ~45%, scooter ~25%, car ~25%, premium ~5%
        if trip_category == "courier":
            # Couriers: mostly bike/scooter, rare car
            if weather_cond in ["heavy_rain", "monsoon_downpour"]:
                rt_probs = [0.10, 0.50, 0.30, 0.10]  # scooters handle rain better
            else:
                rt_probs = [0.35, 0.45, 0.15, 0.05]
        elif weather_cond in ["heavy_rain", "monsoon_downpour"]:
            rt_probs = [0.05, 0.20, 0.50, 0.25]  # rain: shift to cars
        elif has_event:
            rt_probs = [0.30, 0.25, 0.30, 0.15]
        else:
            rt_probs = [0.45, 0.25, 0.25, 0.05]  # normal: bikes dominate
        ride_type = rng.choice(RIDE_TYPES, p=rt_probs)

        # ── Pickup/Dropoff Zones ───────────────────────────────────────────
        p_idx = rng.choice(len(zones), p=weights_arr)
        pickup_zone = zones[p_idx]

        # Dropoff: sometimes same zone (short trip), sometimes different
        # More realistic: distance-based selection with bias toward nearby zones
        if rng.random() < 0.03:
            # Same zone (very short trip)
            dropoff_zone = pickup_zone
        else:
            # Pick a different zone, weighted by inverse distance
            pu_lat, pu_lon = KATHMANDU_ZONES[pickup_zone]
            zone_distances = []
            for j, z in enumerate(zones):
                if z == pickup_zone:
                    zone_distances.append(0.0)  # discourage same zone
                    continue
                z_lat, z_lon = KATHMANDU_ZONES[z]
                d = haversine(pu_lat, pu_lon, z_lat, z_lon)
                zone_distances.append(d)
            zone_distances = np.array(zone_distances)
            # Add small epsilon to avoid divide by zero
            zone_distances = np.array(zone_distances)
            # Convert distance to weights (inverse with noise)
            inv_d = 1.0 / (zone_distances + 0.1)
            # Add randomness: some long-distance trips
            long_trip_bias = np.ones(len(zones)) * 0.02
            drop_weights = inv_d + long_trip_bias
            drop_weights = drop_weights / drop_weights.sum()
            d_idx = rng.choice(len(zones), p=drop_weights)
            dropoff_zone = zones[d_idx]

        # ── Coordinates with noise ─────────────────────────────────────────
        pu_lat, pu_lon = KATHMANDU_ZONES[pickup_zone]
        do_lat, do_lon = KATHMANDU_ZONES[dropoff_zone]

        # Add GPS noise (different amount for different ride types)
        gps_noise = 0.0025  # ~250m spread (realistic urban GPS)
        pu_lat, pu_lon = jitter_coordinates(pu_lat, pu_lon, gps_noise)
        do_lat, do_lon = jitter_coordinates(do_lat, do_lon, gps_noise)

        # ── Trip distance ──────────────────────────────────────────────────
        trip_distance = haversine(pu_lat, pu_lon, do_lat, do_lon)
        # Add road distance multiplier (actual roads are ~1.2-1.8x straight line)
        road_factor = rng.uniform(1.15, 1.65)
        trip_distance *= road_factor
        # Cap at 30km (reasonable max in Kathmandu valley; Nagarkot-Pharping ~25km)
        trip_distance = min(30.0, max(0.1, round(trip_distance, 3)))

        # ── Traffic level ──────────────────────────────────────────────────
        t_probs = traffic_probs_by_hour(hour, weather_cond, has_event)
        traffic_level = rng.choice(TRAFFIC_LEVELS, p=t_probs)

        # ── Speed model (realistic, noisy) ────────────────────────────────
        # Base speeds by traffic level (km/h for Kathmandu)
        base_speed_map = {"free_flow": 30.0, "light": 20.0, "moderate": 12.0}
        base_speed = base_speed_map[traffic_level]

        # Vehicle speed multipliers (bikes weave through traffic faster)
        vehicle_speed_bonus = {"bike": 1.30, "scooter": 1.20, "car": 1.0, "premium_car": 1.0}
        vehicle_factor = vehicle_speed_bonus[ride_type]

        # Speed modifiers
        weather_speed_penalty = {
            "clear": 1.0, "cloudy": 0.95, "light_rain": 0.85,
            "rain": 0.70, "heavy_rain": 0.50, "monsoon_downpour": 0.35
        }
        weather_factor = weather_speed_penalty[weather_cond]

        # Event speed penalty
        if has_event:
            event_penalty_map = {
                "concert_event": 0.8, "political_rally": 0.65, "airport_surge": 0.85,
                "festival": 0.55, "fuel_shortage": 0.90, "monsoon_flooding": 0.30,
                "bandh_strike": 0.25, "accident": 0.40, "road_closure": 0.20
            }
            event_factor = event_penalty_map.get(event_flag, 1.0)
        else:
            event_factor = 1.0

        # Route-specific speed penalty (zone types, river crossings)
        route_penalty = get_route_speed_penalty(pickup_zone, dropoff_zone)

        # Effective speed with noise
        effective_speed = base_speed * vehicle_factor * weather_factor * event_factor * route_penalty
        effective_speed *= (1.0 - trip_adversity * 0.45)
        effective_speed = max(2.0, effective_speed + rng.normal(0, 3.0))

        # ── Actual duration ────────────────────────────────────────────────
        ideal_duration = (trip_distance / effective_speed) * 60.0

        # Heteroscedastic noise scale: longer trips get proportionally larger noise
        dur_scale = max(1.0, ideal_duration / 10.0)

        # Congestion noise: mixture distribution (90% lognormal, 10% Pareto for fat tails)
        if rng.random() < 0.10:
            congestion_noise = rng.pareto(2.5) * dur_scale * 1.5
        else:
            congestion_noise = rng.lognormal(0.5, 0.6) * dur_scale

        # Traffic light / intersection delays scale with trip length
        tl_base = 1.5 if traffic_level == "moderate" else 0.5
        traffic_light_delay = rng.exponential(1.0) * tl_base * max(0.5, ideal_duration / 18.0)

        # Driver behavior variance (proportional to trip length)
        driver_variance = rng.normal(0, max(0.5, ideal_duration * 0.06))

        # Measurement error
        measurement_error = rng.normal(0, 0.3)

        actual_duration = ideal_duration + congestion_noise + traffic_light_delay + driver_variance + measurement_error

        # Trip adversity amplifies all delays (correlated bad-luck factor)
        actual_duration = ideal_duration + (actual_duration - ideal_duration) * (1.0 + trip_adversity * 1.2)
        actual_duration = max(3.0, min(120.0, round(actual_duration, 2)))

        # ── Predicted duration (model estimate, imperfect) ─────────────
        # Prediction has systematic bias + noise + feature blind spots
        # Models tend to underestimate in bad weather/events
        prediction_bias = rng.normal(0.5, ideal_duration * 0.08)  # slight tendency to underestimate
        prediction_noise = rng.normal(0, 2.5)  # Random error (~2.5 min std)
        # Models perform worse in bad conditions
        if has_event or weather_cond in ["rain", "heavy_rain", "monsoon_downpour"]:
            prediction_bias += rng.uniform(-2, 0)  # underestimate in bad conditions
            prediction_noise *= 1.5
        predicted_duration = ideal_duration + prediction_bias + prediction_noise
        predicted_duration = max(1.0, round(predicted_duration, 2))

        # ── Surge multiplier ───────────────────────────────────────────────
        # Surge = base + demand_factor + weather_boost + event_boost + noise
        base_surge = 1.0

        # Demand-based (higher during peak hours)
        if hour in [7, 8, 9, 10, 17, 18, 19, 20]:
            demand_factor = rng.uniform(0.1, 0.8)
        elif hour in [0, 1, 2, 3, 4]:
            demand_factor = rng.uniform(-0.1, 0.1)  # night: low demand
        else:
            demand_factor = rng.uniform(0.0, 0.4)

        # Weather-based surge
        weather_surge = {"clear": 0.0, "cloudy": 0.05, "light_rain": 0.15,
                         "rain": 0.3, "heavy_rain": 0.6, "monsoon_downpour": 0.9}
        w_surge = weather_surge[weather_cond]

        # Event-based surge
        event_surge_map = {
            "none": 0.0, "concert_event": 0.4, "political_rally": 0.3,
            "airport_surge": 0.5, "festival": 0.7, "fuel_shortage": 0.6,
            "monsoon_flooding": 1.0, "bandh_strike": 0.8, "accident": 0.2,
            "road_closure": 0.6,
        }
        e_surge = event_surge_map[event_flag]

        # Ride-type surge (bikes/scooters have minimal surge, cars more)
        rt_surge = {"bike": 0.0, "scooter": 0.03, "car": 0.15, "premium_car": 0.35}

        surge = base_surge + demand_factor + w_surge + e_surge + rt_surge[ride_type]
        surge += rng.normal(0, 0.08 * (1.0 + trip_adversity * 3.0))
        surge = max(1.0, round(surge, 2))

        # ── Estimated wait time ────────────────────────────────────────────
        # Wait time depends on traffic, weather, events, ride type
        base_wait = rng.gamma(2, 2)  # shape=2, scale=2 -> mean ~4 min
        if traffic_level == "moderate":
            base_wait *= 1.8
        elif traffic_level == "light":
            base_wait *= 1.3
        if weather_cond in ["rain", "heavy_rain", "monsoon_downpour"]:
            base_wait *= 1.5
        if has_event:
            base_wait *= 1.6
        # Vehicle-type wait adjustment
        if ride_type == "premium_car":
            base_wait *= 0.6
        elif ride_type == "car":
            base_wait *= 0.9
        elif ride_type == "bike":
            base_wait *= 0.8

        # Adversity increases wait times across all vehicle types
        base_wait *= (1.0 + trip_adversity * 1.2)
        estimated_wait = round(base_wait, 2)
        # Actual wait ~= estimate + noise (but estimate is what we store)
        actual_wait = estimated_wait + rng.normal(0, estimated_wait * 0.2)
        actual_wait = max(0.5, actual_wait)

        # ── Fare Calculation (Pathao/InDrive style) ───────────────────────
        # Base fare by vehicle type (NPR)
        base_fare_map = {"bike": 35, "scooter": 40, "car": 80, "premium_car": 150}
        base_fare = base_fare_map[ride_type]

        # Distance fare (per km, NPR)
        dist_rate_map = {"bike": 18, "scooter": 20, "car": 35, "premium_car": 50}
        distance_fare = round(trip_distance * dist_rate_map[ride_type], 1)

        # Surge applied to total
        total_fare = round((base_fare + distance_fare) * surge, 0)

        # Discount / Promo
        has_promo = rng.random() < 0.15  # 15% of trips use promo
        promo_code = f"SAVE{rng.randint(10, 99)}" if has_promo else "none"
        discount_pct = rng.choice([5, 10, 15, 20, 25, 30]) if has_promo else 0
        discount_amount = round(total_fare * discount_pct / 100, 1)
        final_fare = max(5, total_fare - discount_amount)

        # ── Payment method ────────────────────────────────────────────────
        # Kathmandu: cash still dominant, eSewa/Khalti growing
        pay_probs = [0.45, 0.25, 0.20, 0.10]  # cash, esewa, khalti, card
        payment_method = rng.choice(PAYMENT_METHODS, p=pay_probs)

        # ── Ratings (1-5 scale, realistic distribution) ───────────────────
        # Riders rate drivers, drivers rate riders
        # Most ratings cluster around 4-5, occasional low ratings
        driver_rating = min(5.0, max(1.0, round(rng.normal(4.5, 0.5), 1)))
        rider_rating = min(5.0, max(1.0, round(rng.normal(4.3, 0.6), 1)))

        # ── Parcel weight (courier only) ───────────────────────────────────
        if trip_category == "courier":
            parcel_weight = round(rng.gamma(2, 1.5), 1)  # mean ~3 kg, long tail
            parcel_weight = max(0.1, min(20.0, parcel_weight))
        else:
            parcel_weight = 0.0

        # ── Pickup ETA (driver arrival estimate) ───────────────────────────
        pickup_eta = round(actual_wait + rng.normal(0, actual_wait * 0.15), 1)
        pickup_eta = max(1.0, pickup_eta)

        # ── Pickup/Dropoff timestamps ──────────────────────────────────────
        # Ensure actual_wait is non-negative
        actual_wait = max(0.1, actual_wait)
        pickup_ts = req_ts + timedelta(minutes=actual_wait)
        dropoff_ts = pickup_ts + timedelta(minutes=actual_duration)

        # ── Ride Status ────────────────────────────────────────────────────
        # Status depends on weather/traffic/events
        cancel_prob = 0.05
        if weather_cond in ["heavy_rain", "monsoon_downpour"]:
            cancel_prob += 0.10
        if has_event:
            cancel_prob += 0.05
        if surge > 2.0:
            cancel_prob += 0.08
        if actual_duration > 45:
            cancel_prob += 0.03
        cancel_prob += trip_adversity * 0.12

        if rng.random() < cancel_prob:
            # Cancelled ride
            cancel_type_rand = rng.random()
            if cancel_type_rand < 0.40:
                ride_status = "cancelled_by_rider"
                cancel_reason = "rider_changed_mind"
            elif cancel_type_rand < 0.70:
                ride_status = "cancelled_by_driver"
                cancel_reason = "driver_cancelled"
            elif cancel_type_rand < 0.90:
                ride_status = "no_driver_available"
                cancel_reason = "supply_shortage"
            else:
                ride_status = "cancelled_by_rider"
                cancel_reason = "price_too_high" if surge > 1.5 else "weather_safety"
            # Cancelled rides: timestamps collapsed, actual_duration = 0
            pickup_ts = req_ts
            dropoff_ts = req_ts
            actual_duration = 0.0
            actual_wait = max(0.0, estimated_wait)
        else:
            # Completed or delayed
            ride_status = "delayed" if (actual_duration > predicted_duration * 1.3 and rng.random() < 0.6) else "completed"
            cancel_reason = "none"

        # ── Assemble row ───────────────────────────────────────────────────
        row = {
            "trip_id": trip_id,
            "rider_id_anonymized": rider_id,
            "trip_category": trip_category,
            "ride_type": ride_type,
            "pickup_zone": pickup_zone,
            "dropoff_zone": dropoff_zone,
            "pickup_latitude": round(pu_lat, 6),
            "pickup_longitude": round(pu_lon, 6),
            "dropoff_latitude": round(do_lat, 6),
            "dropoff_longitude": round(do_lon, 6),
            "request_timestamp": req_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "pickup_timestamp": pickup_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "dropoff_timestamp": dropoff_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "trip_distance_km": trip_distance,
            "predicted_duration_minutes": predicted_duration,
            "actual_duration_minutes": actual_duration,
            "pickup_eta_minutes": pickup_eta,
            "estimated_wait_time_minutes": estimated_wait,
            "base_fare_npr": base_fare,
            "distance_fare_npr": distance_fare,
            "surge_multiplier": surge,
            "discount_amount_npr": discount_amount,
            "total_fare_npr": final_fare,
            "promo_code": promo_code,
            "payment_method": payment_method,
            "driver_rating": driver_rating,
            "rider_rating": rider_rating,
            "parcel_weight_kg": parcel_weight,
            "ride_status": ride_status,
            "traffic_level": traffic_level,
            "weather_condition": weather_cond,
            "event_flag": event_flag,
            "cancellation_reason": cancel_reason,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    # Ensure column order
    col_order = [
        "trip_id", "rider_id_anonymized", "trip_category", "ride_type",
        "pickup_zone", "dropoff_zone",
        "pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude",
        "request_timestamp", "pickup_timestamp", "dropoff_timestamp",
        "trip_distance_km", "predicted_duration_minutes", "actual_duration_minutes",
        "pickup_eta_minutes", "estimated_wait_time_minutes",
        "base_fare_npr", "distance_fare_npr", "surge_multiplier",
        "discount_amount_npr", "total_fare_npr", "promo_code", "payment_method",
        "driver_rating", "rider_rating", "parcel_weight_kg",
        "ride_status", "traffic_level", "weather_condition", "event_flag",
        "cancellation_reason",
    ]
    return df[col_order]


def analyze(df, label=""):
    """Print summary statistics for verification."""
    print(f"\n{'='*60}")
    print(f"DATA ANALYSIS: {label}")
    print(f"{'='*60}")

    print(f"\nRows: {len(df):,} | Columns: {len(df.columns)}")

    print("\n─ Trip Category ─")
    print(df["trip_category"].value_counts(normalize=True).round(3).to_string())

    print("\n─ Ride Type ─")
    print(df["ride_type"].value_counts(normalize=True).round(3).to_string())

    print("\n─ Zones ─")
    print(f"  Unique pickup zones:  {df['pickup_zone'].nunique()}")
    print(f"  Unique dropoff zones: {df['dropoff_zone'].nunique()}")

    print("\n─ Traffic Level ─")
    print(df["traffic_level"].value_counts(normalize=True).round(3).to_string())

    print("\n─ Weather Condition ─")
    print(df["weather_condition"].value_counts(normalize=True).round(3).to_string())

    print("\n─ Event Flag ─")
    print(df["event_flag"].value_counts(normalize=True).round(3).to_string())

    print("\n─ Ride Status ─")
    print(df["ride_status"].value_counts(normalize=True).round(3).to_string())

    print("\n─ Payment Method ─")
    print(df["payment_method"].value_counts(normalize=True).round(3).to_string())

    print("\n─ Surge Multiplier ─")
    print(df["surge_multiplier"].describe().round(3).to_string())

    print("\n─ Fare (NPR) ─")
    print(df["total_fare_npr"].describe().round(2).to_string())

    print("\n─ Ratings ─")
    print(f"  Driver rating: {df['driver_rating'].mean():.2f} ± {df['driver_rating'].std():.2f}")
    print(f"  Rider rating:  {df['rider_rating'].mean():.2f} ± {df['rider_rating'].std():.2f}")

    comp = df[df["actual_duration_minutes"] > 0]
    if len(comp) > 0:
        print("\n─ Duration (completed only) ─")
        print(comp["actual_duration_minutes"].describe().round(2).to_string())

        dur_error = comp["actual_duration_minutes"] - comp["predicted_duration_minutes"]
        print(f"\n  Abs duration error (mean): {dur_error.abs().mean():.2f} min")
        print(f"  Duration error (std):      {dur_error.std():.2f} min")
        print(f"  Distance-Duration corr:    {comp['trip_distance_km'].corr(comp['actual_duration_minutes']):.4f}")

    print("\n─ Lat/Lng Spread ─")
    print(f"  Pickup lat:  {df['pickup_latitude'].min():.4f} – {df['pickup_latitude'].max():.4f}  (range: {df['pickup_latitude'].max() - df['pickup_latitude'].min():.4f})")
    print(f"  Pickup lon:  {df['pickup_longitude'].min():.4f} – {df['pickup_longitude'].max():.4f}  (range: {df['pickup_longitude'].max() - df['pickup_longitude'].min():.4f})")
    print(f"  Dropoff lat: {df['dropoff_latitude'].min():.4f} – {df['dropoff_latitude'].max():.4f}")
    print(f"  Dropoff lon: {df['dropoff_longitude'].min():.4f} – {df['dropoff_longitude'].max():.4f}")

    # Date range
    print(f"\n─ Date Range ─")
    ts_series = pd.to_datetime(df["request_timestamp"])
    print(f"  {ts_series.min()} to {ts_series.max()}")
    months = sorted(ts_series.dt.month.unique())
    print(f"  Months present: {list(months)}")
    seasons = {get_season(m) for m in months}
    print(f"  Seasons represented: {seasons}")
    # Don't persist temporary 'ts' column in the dataframe


# ── SMOTE-based minority class oversampling ────────────────────────────────────
def apply_smote_enrichment(df, target_col="traffic_level", k_neighbors=5, noise_level=0.05):
    """
    SMOTE-inspired synthetic minority oversampling for categorical-numerical data.
    
    For each minority class in target_col, generates synthetic samples by:
    1. Selecting a random sample from the minority class
    2. Finding k nearest neighbors (within same class) using GPS + distance features
    3. Interpolating between them to create a new synthetic sample
    4. Adding Gaussian noise to break perfect interpolation
    
    Args:
        df: Input dataframe
        target_col: Column to balance (categorical)
        k_neighbors: Number of neighbors for interpolation
        noise_level: Amount of random noise to add (0=perfect interpolation, 0.1=noisy)
    
    Returns:
        Enriched dataframe with synthetic minority samples appended
    """
    np.random.seed(_SEED)
    rng = np.random.RandomState(_SEED + 1)
    
    counts = df[target_col].value_counts()
    majority_count = counts.max()
    
    print(f"\n{'='*60}")
    print(f"SMOTE Enrichment for '{target_col}'")
    print(f"{'='*60}")
    print(f"Class distribution before:")
    for cls, cnt in counts.items():
        ratio = cnt / majority_count
        print(f"  {cls}: {cnt} ({ratio:.1%} of majority)")
    
    # Numeric columns to interpolate (exclude IDs, timestamps, strings)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove derived/target columns that shouldn't be interpolated
    exclude_interp = ["actual_duration_minutes", "predicted_duration_minutes",
                       "surge_multiplier", "estimated_wait_time_minutes",
                       "base_fare_npr", "distance_fare_npr", "total_fare_npr",
                       "discount_amount_npr", "driver_rating", "rider_rating",
                       "parcel_weight_kg", "pickup_eta_minutes"]
    numeric_cols = [c for c in numeric_cols if c not in exclude_interp and c in df.columns]
    
    # Categorical columns to copy (pick majority vote or random from one parent)
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    synthetic_rows = []
    
    for cls, cnt in counts.items():
        if cnt >= majority_count * 0.85:  # skip if >= 85% of majority
            continue
        
        n_to_generate = max(0, int(majority_count * 0.85 - cnt))
        print(f"  Generating {n_to_generate} synthetic samples for '{cls}'...")
        
        class_df = df[df[target_col] == cls].reset_index(drop=True)
        if len(class_df) < 3:
            continue
        
        for _ in range(n_to_generate):
            # Pick a random base sample from the minority class
            idx = rng.randint(0, len(class_df))
            base = class_df.iloc[idx]
            
            # Find k nearest neighbors within the same class (using GPS distance)
            base_lat, base_lon = base["pickup_latitude"], base["pickup_longitude"]
            distances = []
            for j in range(len(class_df)):
                if j == idx:
                    continue
                other = class_df.iloc[j]
                d = haversine(base_lat, base_lon,
                             other["pickup_latitude"], other["pickup_longitude"])
                distances.append((d, j))
            
            distances.sort(key=lambda x: x[0])
            neighbor_indices = [j for _, j in distances[:k_neighbors]]
            if not neighbor_indices:
                continue
            
            # Randomly select one neighbor
            neighbor = class_df.iloc[rng.choice(neighbor_indices)]
            
            # Interpolation weight (0.3-0.7 range for diversity)
            alpha = rng.uniform(0.3, 0.7)
            
            synth = {}
            # Interpolate numeric columns with noise
            for col in numeric_cols:
                if col in base.index and col in neighbor.index:
                    val = alpha * base[col] + (1 - alpha) * neighbor[col]
                    # Add noise proportional to the spread between the two values
                    spread = abs(base[col] - neighbor[col])
                    noise = rng.normal(0, max(0.001, spread * noise_level))
                    synth[col] = val + noise
            
            # Copy categorical columns randomly from one parent
            for col in cat_cols:
                if col in base.index:
                    synth[col] = base[col] if rng.random() < 0.5 else neighbor[col]
            
            # Regenerate noisy numeric features from the interpolated positions
            if "pickup_latitude" in synth and "pickup_longitude" in synth:
                pu_lat = synth["pickup_latitude"]
                pu_lon = synth["pickup_longitude"]
                
                if "dropoff_latitude" in synth and "dropoff_longitude" in synth:
                    do_lat = synth["dropoff_latitude"]
                    do_lon = synth["dropoff_longitude"]
                    synth["trip_distance_km"] = haversine(pu_lat, pu_lon, do_lat, do_lon) * rng.uniform(1.15, 1.65)
                
                # Recompute duration based on distance + traffic noise
                if "trip_distance_km" in synth:
                    base_speed = 20.0 + rng.normal(0, 5)
                    ideal_dur = (synth["trip_distance_km"] / max(2, base_speed)) * 60
                    synth["actual_duration_minutes"] = max(3.0, min(120.0,
                        ideal_dur + rng.lognormal(0.5, 0.6) + rng.normal(0, 2)))
                    synth["predicted_duration_minutes"] = max(1.0,
                        ideal_dur + rng.normal(0.5, ideal_dur * 0.08) + rng.normal(0, 2.5))
                
                # Regenerate surge
                synth["surge_multiplier"] = max(1.0,
                    round(1.0 + rng.uniform(0, 0.8) + rng.uniform(0, 0.4), 2))
                synth["estimated_wait_time_minutes"] = max(0.5,
                    round(rng.gamma(2, 2) + rng.uniform(0, 2), 2))
                synth["pickup_eta_minutes"] = max(1.0,
                    round(synth["estimated_wait_time_minutes"] + rng.normal(0, 1), 1))
                
                # Regenerate fare columns from distance
                rt = synth.get("ride_type", "bike")
                base_fare_map = {"bike": 35, "scooter": 40, "car": 80, "premium_car": 150}
                dist_rate_map = {"bike": 18, "scooter": 20, "car": 35, "premium_car": 50}
                synth["base_fare_npr"] = base_fare_map.get(rt, 35)
                synth["distance_fare_npr"] = round(synth["trip_distance_km"] * dist_rate_map.get(rt, 18), 1)
                raw_total = (synth["base_fare_npr"] + synth["distance_fare_npr"]) * synth["surge_multiplier"]
                synth["discount_amount_npr"] = 0.0
                synth["total_fare_npr"] = max(5, round(raw_total, 1))
                synth["promo_code"] = "none"
                
                # Regenerate ratings
                synth["driver_rating"] = min(5.0, max(1.0, round(rng.normal(4.5, 0.5), 1)))
                synth["rider_rating"] = min(5.0, max(1.0, round(rng.normal(4.3, 0.6), 1)))
                
                # Regenerate parcel weight for courier
                synth["parcel_weight_kg"] = round(rng.gamma(2, 1.5), 1) if synth.get("trip_category") == "courier" else 0.0
            
            # Generate unique IDs and fix columns
            synth["trip_id"] = f"TRIP_SYNTH_{rng.randint(100000000, 999999999)}"
            synth["rider_id_anonymized"] = f"RDR_{rng.randint(100000, 999999)}"
            synth["cancellation_reason"] = "none"
            # Force non-cancelled status for synthetic samples
            synth["ride_status"] = "completed"
            # Ensure timestamps exist (regenerate if missing)
            if "request_timestamp" not in synth:
                synth["request_timestamp"] = base["request_timestamp"]
                synth["pickup_timestamp"] = base["pickup_timestamp"]
                synth["dropoff_timestamp"] = base["dropoff_timestamp"]
            
            synthetic_rows.append(synth)
    
    if synthetic_rows:
        synth_df = pd.DataFrame(synthetic_rows)
        # Ensure column order matches
        col_order = [c for c in df.columns if c in synth_df.columns]
        synth_df = synth_df[col_order]
        enriched = pd.concat([df, synth_df], ignore_index=True)
        
        new_counts = enriched[target_col].value_counts()
        print(f"\nClass distribution after:")
        for cls, cnt in new_counts.items():
            print(f"  {cls}: {cnt}")
    else:
        enriched = df
        print("  No enrichment needed (classes already balanced)")
    
    return enriched


def main():
    parser = argparse.ArgumentParser(description="Generate realistic Kathmandu rides data")
    parser.add_argument("--n", type=int, default=5000, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=_SEED, help="Random seed")
    parser.add_argument("--output", type=str, default=_OUTPUT, help="Output CSV path")
    parser.add_argument("--smote", action="store_true",
                        help="Apply SMOTE-like minority class oversampling after generation")
    parser.add_argument("--smote-target", type=str, default="traffic_level",
                        choices=["traffic_level", "ride_type", "weather_condition"],
                        help="Target column for SMOTE balancing (default: traffic_level)")
    args = parser.parse_args()

    print(f"Generating {args.n:,} realistic Kathmandu rides (seed={args.seed})...")
    df = generate(n_rows=args.n, seed=args.seed)

    # Optional SMOTE enrichment
    if args.smote:
        df = apply_smote_enrichment(
            df, target_col=args.smote_target, k_neighbors=5, noise_level=0.1
        )

    # Analyze
    analyze(df, label=f"{len(df)} rows")

    # Save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nSaved to: {args.output}")
    print(f"File size: {os.path.getsize(args.output) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
