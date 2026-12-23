"""
4_predict.py
============
Command-line prediction script that loads our trained AI model
(models/uber_demand_model.joblib) and predicts Uber ride demand for any
zone, date/time, weather, temperature, holiday, or special event!

Example usage:
    python 4_predict.py --zone Nightlife_District --timestamp "2026-05-02 23:00" --weather Rain --event 1
    python 4_predict.py --zone Tech_Park --timestamp "2026-05-04 09:00" --weather Clear
"""

import argparse
from importlib import import_module
from pathlib import Path
import joblib
import pandas as pd

features_mod = import_module("2_features")
FEATURE_COLUMNS = features_mod.FEATURE_COLUMNS
add_time_features = features_mod.add_time_features

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "uber_demand.csv"
MODEL_FILE = PROJECT_DIR / "models" / "uber_demand_model.joblib"


def estimate_historical_lags(
    hist_df: pd.DataFrame,
    zone: str,
    target_ts: pd.Timestamp,
) -> dict[str, float]:
    """
    Computes realistic lag & rolling features for a future timestamp using the
    most recent matching zone/hour/day-of-week patterns from historical data.

    In a LIVE Uber production system, these values would come straight from
    real-time trip logs (1 hour ago, yesterday, last week).
    """
    zone_df = hist_df[hist_df["zone"] == zone].copy()
    if zone_df.empty:
        raise ValueError(f"Unknown zone '{zone}'. Valid zones: {sorted(hist_df['zone'].unique().tolist())}")

    zone_df["hour"] = zone_df["timestamp"].dt.hour
    zone_df["dow"] = zone_df["timestamp"].dt.dayofweek

    # Helper: average demand in this zone at a specific (hour, weekend/dow) pattern
    def pattern_avg(ts: pd.Timestamp) -> float:
        exact = zone_df[(zone_df["hour"] == ts.hour) & (zone_df["dow"] == ts.dayofweek)]
        if not exact.empty:
            return float(exact["demand"].tail(4).mean())
        by_hour = zone_df[zone_df["hour"] == ts.hour]
        return float(by_hour["demand"].mean())

    # If the requested timestamp exists strictly after historical data, look up exact past rows if present
    exact_lookup = zone_df.set_index("timestamp")["demand"]

    def get_lag(hours_back: int) -> float:
        ts_back = target_ts - pd.Timedelta(hours=hours_back)
        if ts_back in exact_lookup.index:
            return float(exact_lookup.loc[ts_back])
        return round(pattern_avg(ts_back), 2)

    lag_1h = get_lag(1)
    lag_24h = get_lag(24)
    lag_168h = get_lag(168)

    recent_3 = [get_lag(h) for h in (1, 2, 3)]
    recent_24 = [get_lag(h) for h in range(1, 25)]

    return {
        "lag_1h": lag_1h,
        "lag_24h": lag_24h,
        "lag_168h": lag_168h,
        "rolling_mean_3h": round(sum(recent_3) / len(recent_3), 2),
        "rolling_mean_24h": round(sum(recent_24) / len(recent_24), 2),
    }


def surge_label(predicted_demand: float, zone_avg: float) -> tuple[str, str]:
    """Converts raw predicted demand into an intuitive Uber surge pricing badge."""
    ratio = predicted_demand / max(zone_avg, 1.0)
    if ratio < 0.7:
        return "LOW", "1.0x (Plenty of drivers)"
    if ratio < 1.25:
        return "MODERATE", "1.0x - 1.1x (Normal)"
    if ratio < 1.75:
        return "HIGH", "1.2x - 1.5x (Busy hour)"
    return "SURGE ALERT", "1.6x - 2.2x+ (Position more drivers!)"


def predict_single(
    model,
    hist_df: pd.DataFrame,
    zone: str,
    timestamp_str: str,
    weather: str,
    temperature_c: float,
    is_holiday: int,
    special_event: int,
) -> dict:
    """Runs a single prediction through the exact same feature pipeline + model."""
    target_ts = pd.to_datetime(timestamp_str)
    lags = estimate_historical_lags(hist_df, zone, target_ts)

    row = pd.DataFrame([{
        "timestamp": target_ts,
        "zone": zone,
        "weather": weather,
        "temperature_c": temperature_c,
        "is_holiday": is_holiday,
        "special_event": special_event,
        **lags,
    }])

    # Reuse add_time_features from 2_features.py so sin/cos math matches training!
    row = add_time_features(row)

    # Select features in the exact same order the model was trained on
    X_new = row[FEATURE_COLUMNS]
    raw_pred = float(model.predict(X_new)[0])
    predicted = max(0.0, raw_pred)

    zone_avg = float(hist_df[hist_df["zone"] == zone]["demand"].mean())
    level, surge_text = surge_label(predicted, zone_avg)

    return {
        "zone": zone,
        "timestamp": target_ts.strftime("%Y-%m-%d %H:%M (%A)"),
        "weather": weather,
        "temperature_c": temperature_c,
        "is_holiday": is_holiday,
        "special_event": special_event,
        "predicted_demand": round(predicted, 1),
        "predicted_rides_rounded": round(predicted),
        "zone_avg_demand": round(zone_avg, 1),
        "surge_level": level,
        "surge_estimate": surge_text,
        "lags_used": lags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict hourly Uber ride demand.")
    parser.add_argument("--zone", default="Downtown", help="City zone name")
    parser.add_argument("--timestamp", default="2026-05-01 18:00", help="YYYY-MM-DD HH:MM")
    parser.add_argument("--weather", default="Clear", choices=["Clear", "Cloudy", "Rain", "Storm"])
    parser.add_argument("--temp", type=float, default=22.0, help="Temperature in Celsius")
    parser.add_argument("--holiday", type=int, default=0, choices=[0, 1])
    parser.add_argument("--event", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    model = joblib.load(MODEL_FILE)
    hist_df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])

    result = predict_single(
        model=model,
        hist_df=hist_df,
        zone=args.zone,
        timestamp_str=args.timestamp,
        weather=args.weather,
        temperature_c=args.temp,
        is_holiday=args.holiday,
        special_event=args.event,
    )

    print("\n=== Uber Demand Prediction ===")
    print(f"Zone          : {result['zone']}")
    print(f"Time          : {result['timestamp']}")
    print(f"Weather       : {result['weather']} ({result['temperature_c']}°C)")
    print(f"Holiday/Event : holiday={result['is_holiday']}, event={result['special_event']}")
    print("-" * 40)
    print(f"Predicted     : ~{result['predicted_rides_rounded']} rides/hour ({result['predicted_demand']})")
    print(f"Zone Average  : {result['zone_avg_demand']} rides/hour")
    print(f"Surge Status  : {result['surge_level']} -> {result['surge_estimate']}")
    print("-" * 40)
    print("Recent lag features fed to model:")
    for k, v in result["lags_used"].items():
        print(f"  {k:<18}: {v}")


if __name__ == "__main__":
    main()
