"""
1_generate_data.py
==================
Creates a realistic synthetic Uber ride demand dataset and saves it to:
    data/uber_demand.csv

Why generate synthetic data first?
- You can run the whole ML pipeline immediately with zero downloads.
- You know the exact "ground truth" patterns (rush hours, rain boost,
  weekends, nightlife spikes, events), which makes learning ML MUCH easier!
- Later, you can replace data/uber_demand.csv with a real dataset
  (e.g., NYC TLC Taxi / Uber pickups aggregated by zone & hour) as long
  as it has the same column names.
"""

from pathlib import Path  # Safe cross-platform file paths (Windows / Mac / Linux)
import numpy as np        # Fast numerical arrays, math functions, random numbers
import pandas as pd       # Tables (DataFrames), dates, CSV reading/writing


# =====================================================================
# 1. CONFIGURATION CONSTANTS
# =====================================================================
PROJECT_DIR = Path(__file__).resolve().parent   # Folder where this script lives
DATA_DIR = PROJECT_DIR / "data"                 # Subfolder for CSV datasets
OUTPUT_FILE = DATA_DIR / "uber_demand.csv"      # Final output CSV path

START_DATE = "2026-01-01 00:00:00"
NUM_DAYS = 120                                  # 120 days × 24 hrs × 6 zones = 17,280 rows
RANDOM_SEED = 42                                # Fixed seed = reproducible results every run

# Six realistic city zones with distinct demand personalities
ZONES = [
    "Downtown",
    "Airport",
    "Tech_Park",
    "Nightlife_District",
    "Suburbs",
    "University",
]

# Base average rides per hour for each zone (before time/weather effects)
ZONE_BASE_DEMAND = {
    "Downtown": 42.0,
    "Airport": 34.0,
    "Tech_Park": 28.0,
    "Nightlife_District": 24.0,
    "Suburbs": 18.0,
    "University": 22.0,
}

# Weather types, how likely each is, and how much it multiplies ride demand
WEATHER_TYPES = ["Clear", "Cloudy", "Rain", "Storm"]
WEATHER_PROBS = [0.55, 0.25, 0.15, 0.05]
WEATHER_MULTIPLIER = {
    "Clear": 1.00,   # Normal demand
    "Cloudy": 1.05,  # Slight bump
    "Rain": 1.32,    # Many people skip walking/biking -> call Uber!
    "Storm": 1.55,   # Heavy spike in ride requests
}

# Simulated public holiday dates (YYYY-MM-DD)
HOLIDAY_DATES = {
    "2026-01-01",
    "2026-01-26",
    "2026-02-14",
    "2026-03-04",
    "2026-04-03",
}


def hourly_multiplier(zone: str, hour: int, is_weekend: bool) -> float:
    """
    Returns a realistic demand multiplier for a given (zone, hour, weekend) combo.

    We use Gaussian "bell curves" centered around peak hours:
        exp(-0.5 * ((hour - peak) / width) ** 2)
    That peaks at 1.0 when hour == peak and fades smoothly away from the peak.
    """
    def peak(center: float, width: float) -> float:
        # Handle wrap-around around midnight (e.g., 23:00 is 1 hour from 00:00)
        distance = min(abs(hour - center), 24 - abs(hour - center))
        return float(np.exp(-0.5 * (distance / width) ** 2))

    if zone == "Downtown":
        if not is_weekend:
            # Strong morning commute, lunch bump, and evening rush
            return 0.35 + 1.15 * peak(8.5, 1.8) + 0.45 * peak(13.0, 1.5) + 1.30 * peak(18.0, 2.0)
        # Relaxed weekend midday/evening shopping & dining
        return 0.30 + 0.75 * peak(14.0, 3.0) + 0.85 * peak(20.0, 2.5)

    if zone == "Airport":
        # Airports stay busy almost every day, peaking early morning & evening flights
        weekend_boost = 1.10 if is_weekend else 1.00
        return weekend_boost * (0.45 + 0.90 * peak(6.5, 2.2) + 0.65 * peak(14.0, 3.0) + 0.95 * peak(19.5, 2.5))

    if zone == "Tech_Park":
        if not is_weekend:
            # Sharp weekday arrival (9am) and departure (6pm) spikes
            return 0.20 + 1.45 * peak(9.0, 1.4) + 0.35 * peak(13.0, 1.2) + 1.50 * peak(18.0, 1.5)
        # Almost empty on weekends
        return 0.15 + 0.20 * peak(13.0, 3.0)

    if zone == "Nightlife_District":
        if not is_weekend:
            # Quiet daytime, lively late evening
            return 0.18 + 0.95 * peak(21.5, 2.2)
        # Huge Friday/Saturday/weekend late-night rush (peaks near midnight!)
        return 0.22 + 1.95 * peak(23.0, 2.4)

    if zone == "Suburbs":
        if not is_weekend:
            # Commuters leave in the morning and come back in the evening
            return 0.28 + 0.95 * peak(7.5, 1.6) + 0.80 * peak(17.5, 2.0)
        # Errands & family outings
        return 0.32 + 0.65 * peak(11.5, 2.8) + 0.55 * peak(18.5, 2.5)

    if zone == "University":
        if not is_weekend:
            # Class transitions and afternoon hangouts
            return 0.25 + 0.85 * peak(9.5, 2.0) + 0.80 * peak(16.0, 2.2) + 0.60 * peak(20.5, 2.0)
        # Weekend evenings stay active
        return 0.22 + 0.55 * peak(15.0, 2.8) + 0.95 * peak(21.5, 2.3)

    return 1.0


def generate_uber_data() -> pd.DataFrame:
    """Builds the full hourly DataFrame across all days and zones."""
    # Create a modern NumPy random number generator with a fixed seed
    rng = np.random.default_rng(RANDOM_SEED)

    # Create every single hour timestamp for NUM_DAYS days
    timestamps = pd.date_range(start=START_DATE, periods=NUM_DAYS * 24, freq="h")

    # ------------------------------------------------------------------
    # Simulate city-wide weather & temperature (shared across all zones)
    # Weather tends to persist for a few hours instead of flipping randomly
    # every single hour, so we simulate simple "sticky" weather transitions.
    # ------------------------------------------------------------------
    weather_series = []
    temp_series = []
    current_weather = "Clear"

    for i, ts in enumerate(timestamps):
        # 80% chance weather stays the same as the previous hour; 20% chance it changes
        if rng.random() < 0.20:
            current_weather = str(rng.choice(WEATHER_TYPES, p=WEATHER_PROBS))
        weather_series.append(current_weather)

        # Realistic temperature: seasonal warming + daily afternoon peak + small noise
        day_index = i / 24.0
        seasonal = 18.0 + 7.0 * (day_index / NUM_DAYS)                  # 18°C -> 25°C
        daily_cycle = -4.5 * np.cos(2 * np.pi * (ts.hour - 3) / 24.0)   # Cold ~3am, warm ~3pm
        weather_cool = {"Clear": 1.0, "Cloudy": -0.8, "Rain": -2.5, "Storm": -4.0}[current_weather]
        noise = rng.normal(0.0, 0.9)
        temp_series.append(round(seasonal + daily_cycle + weather_cool + noise, 1))

    # ------------------------------------------------------------------
    # Generate one row per (timestamp, zone)
    # ------------------------------------------------------------------
    rows = []

    for i, ts in enumerate(timestamps):
        hour = ts.hour
        day_of_week = ts.dayofweek                       # 0=Monday ... 6=Sunday
        is_weekend = day_of_week >= 5
        # Friday night feels like nightlife weekend!
        is_nightlife_peak = (day_of_week == 4 and hour >= 19) or (day_of_week == 5 and (hour >= 19 or hour <= 2))
        date_str = ts.strftime("%Y-%m-%d")
        is_holiday = int(date_str in HOLIDAY_DATES)
        weather = weather_series[i]
        temperature_c = temp_series[i]

        # Gentle city growth trend (+10% over 120 days)
        trend_factor = 1.0 + 0.10 * (i / len(timestamps))

        # Extreme cold or heat slightly nudges people into rides instead of walking
        temp_factor = 1.0 + 0.008 * max(0.0, abs(temperature_c - 22.0) - 4.0)

        for zone in ZONES:
            base = ZONE_BASE_DEMAND[zone]
            tod_factor = hourly_multiplier(zone, hour, is_weekend or (zone == "Nightlife_District" and is_nightlife_peak))
            w_factor = WEATHER_MULTIPLIER[weather]

            # Holidays reduce office/university commutes but boost leisure/airport
            if is_holiday:
                if zone in ("Tech_Park", "University"):
                    holiday_factor = 0.45
                elif zone in ("Nightlife_District", "Airport", "Downtown"):
                    holiday_factor = 1.25
                else:
                    holiday_factor = 1.05
            else:
                holiday_factor = 1.00

            # Random special events (concerts, matches, conferences) ~2% of evening hours
            is_event_window = 16 <= hour <= 23 and zone in ("Downtown", "Nightlife_District", "University")
            special_event = int(is_event_window and rng.random() < 0.025)
            event_factor = 1.65 if special_event else 1.00

            # Expected average ride count (lambda for Poisson distribution)
            expected_demand = base * tod_factor * w_factor * holiday_factor * event_factor * trend_factor * temp_factor
            expected_demand = max(1.0, expected_demand)  # Never below 1 ride/hr expected

            # Draw an actual integer ride count with natural random fluctuation
            actual_demand = int(rng.poisson(lam=expected_demand))

            rows.append({
                "timestamp": ts,
                "zone": zone,
                "weather": weather,
                "temperature_c": temperature_c,
                "is_holiday": is_holiday,
                "special_event": special_event,
                "demand": actual_demand,
            })

    # Convert the list of Python dicts into a pandas DataFrame
    df = pd.DataFrame(rows)
    return df


def main() -> None:
    """Entry point: creates data/ folder, generates CSV, and prints a summary."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_uber_data()
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved dataset to: {OUTPUT_FILE}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Date range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Zones: {df['zone'].unique().tolist()}")
    print("\nAverage hourly demand per zone:")
    print(df.groupby("zone")["demand"].mean().round(1).sort_values(ascending=False).to_string())
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
