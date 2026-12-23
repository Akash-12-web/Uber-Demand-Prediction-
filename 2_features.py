"""
2_features.py
=============
Shared Feature Engineering module used by BOTH:
  - 3_train_model.py  (when training the AI model)
  - 4_predict.py      (when predicting future demand)
  - app.py            (interactive Streamlit dashboard)

Why put this in a separate shared file?
To guarantee zero "training-serving skew" — the model ALWAYS receives
the exact same features calculated in the exact same way!
"""

import numpy as np
import pandas as pd


# Target column = the number we want the ML model to predict
TARGET_COLUMN = "demand"

# Numeric columns created or already present in the dataset
NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "temperature_c",
    "is_holiday",
    "special_event",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_mean_3h",
    "rolling_mean_24h",
]

# Text (categorical) columns that our scikit-learn Pipeline will one-hot encode
CATEGORICAL_FEATURES = [
    "zone",
    "weather",
]

# Full list of input feature columns fed into every model
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts the raw `timestamp` column into numerical time signals.

    Includes CYCLICAL (sin / cos) encoding for hour and day_of_week:
      Hour 23 (11 PM) and Hour 0 (12 AM) are only 1 hour apart in real life,
      but raw numbers 23 and 0 look 23 units apart to a model!
      Mapping them onto a circle using sin() and cos() keeps 23 and 0 right
      next to each other.
    """
    out = df.copy()  # Never mutate the caller's original DataFrame

    # Ensure timestamp is a real pandas datetime type (not plain text)
    out["timestamp"] = pd.to_datetime(out["timestamp"])

    out["hour"] = out["timestamp"].dt.hour                    # 0..23
    out["day_of_week"] = out["timestamp"].dt.dayofweek        # 0=Mon..6=Sun
    out["month"] = out["timestamp"].dt.month                  # 1..12
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int) # 1 if Sat/Sun else 0

    # Cyclical encoding onto the unit circle (angle in radians = 2*pi * value / period)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)

    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds historical demand memory ("lag" and "rolling average" features).

    CRITICAL RULE — AVOID DATA LEAKAGE:
    When predicting demand at time T, we are ONLY allowed to look at demand
    strictly BEFORE time T (T-1, T-2, ...).
    That is why we call `.shift(1)` BEFORE `.rolling(...)`!
    Without `.shift(1)`, the rolling average would accidentally include the
    target value we're trying to predict — cheating!
    """
    out = df.copy()

    # Sort chronologically within each zone so shift(1) always means "1 hour earlier"
    out = out.sort_values(["zone", "timestamp"]).reset_index(drop=True)

    # Group by zone so Downtown's history never leaks into Airport's history
    grouped_demand = out.groupby("zone")[TARGET_COLUMN]

    # Lag features: exact past demand values
    out["lag_1h"] = grouped_demand.shift(1)      # Demand 1 hour ago
    out["lag_24h"] = grouped_demand.shift(24)    # Demand same hour yesterday
    out["lag_168h"] = grouped_demand.shift(168)  # Demand same hour last week (7 * 24)

    # Rolling average features: smoothed recent trend (shifted by 1 to avoid leakage!)
    out["rolling_mean_3h"] = grouped_demand.transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    out["rolling_mean_24h"] = grouped_demand.transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=1).mean()
    )

    return out


def build_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """
    Runs the complete feature engineering pipeline in order:
      1. Calendar & cyclical time features
      2. Zone-specific lag & rolling demand features
      3. Optional removal of early rows whose 7-day lag (lag_168h) is NaN
    """
    out = add_time_features(df)
    out = add_lag_and_rolling_features(out)

    if drop_na:
        # The first 168 hours (7 days) of each zone don't have a "last week" lag yet
        out = out.dropna(subset=["lag_1h", "lag_24h", "lag_168h", "rolling_mean_3h", "rolling_mean_24h"])

    # Return sorted by timestamp globally so train/test time-splits are super clean
    return out.sort_values(["timestamp", "zone"]).reset_index(drop=True)
