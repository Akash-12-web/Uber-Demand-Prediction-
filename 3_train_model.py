"""
3_train_model.py
================
Loads data/uber_demand.csv, engineers features, splits chronologically into
train (first 80%) and test (last 20%), trains 4 ML models using scikit-learn
Pipelines, evaluates them, computes feature importance, and saves the winner to:
    models/uber_demand_model.joblib
    models/metrics.json
"""

from importlib import import_module
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import our shared feature engineering module (filename starts with a digit)
features_mod = import_module("2_features")
FEATURE_COLUMNS = features_mod.FEATURE_COLUMNS
NUMERIC_FEATURES = features_mod.NUMERIC_FEATURES
CATEGORICAL_FEATURES = features_mod.CATEGORICAL_FEATURES
TARGET_COLUMN = features_mod.TARGET_COLUMN
build_features = features_mod.build_features


# =====================================================================
# 1. FILE PATHS
# =====================================================================
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "uber_demand.csv"
MODELS_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODELS_DIR / "uber_demand_model.joblib"
METRICS_FILE = MODELS_DIR / "metrics.json"

TRAIN_RATIO = 0.80  # First 80% of timestamps = train, last 20% = unseen future test


def make_preprocessor() -> ColumnTransformer:
    """
    Creates the preprocessing block that transforms raw feature columns
    into clean numbers before the ML model sees them:
      - Numeric columns     -> StandardScaler  (mean = 0, std = 1)
      - Categorical columns -> OneHotEncoder   (text -> 0/1 indicator columns)

    Why put this inside a scikit-learn Pipeline?
    Because `.fit()` only learns the mean/std/categories from the TRAINING set
    and automatically applies those exact rules to the test set and future data!
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",  # Ignore any extra columns not listed above
    )


def build_models() -> dict[str, Pipeline]:
    """
    Defines 4 progressively smarter models so we can prove that more
    advanced AI actually improves accuracy over simpler baselines.
    """
    return {
        # 1) Dumb baseline: always predicts the average training demand
        "Baseline (Mean)": Pipeline(steps=[
            ("preprocessor", make_preprocessor()),
            ("model", DummyRegressor(strategy="mean")),
        ]),
        # 2) Linear model with L2 regularization (prevents overly huge weights)
        "Ridge Regression": Pipeline(steps=[
            ("preprocessor", make_preprocessor()),
            ("model", Ridge(alpha=1.0)),
        ]),
        # 3) Ensemble of 150 independent decision trees averaged together
        "Random Forest": Pipeline(steps=[
            ("preprocessor", make_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=150,
                    max_depth=14,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,  # Use all CPU cores for faster training
                ),
            ),
        ]),
        # 4) Histogram Gradient Boosting (fast sequential boosted trees —
        #    same algorithm family as LightGBM & XGBoost!)
        "Gradient Boosting": Pipeline(steps=[
            ("preprocessor", make_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    max_depth=7,
                    learning_rate=0.05,
                    min_samples_leaf=20,
                    l2_regularization=0.1,
                    random_state=42,
                ),
            ),
        ]),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """
    Computes three standard regression evaluation metrics:
      - MAE  (Mean Absolute Error):      average rides off per hour (lower = better)
      - RMSE (Root Mean Squared Error):  penalizes big errors more (lower = better)
      - R2   (R-squared):                1.0 = perfect, 0.0 = mean baseline (higher = better)
    """
    # Ride demand cannot be negative, so clip predictions at 0
    y_pred_clipped = np.clip(y_pred, 0.0, None)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred_clipped)), 3),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred_clipped)), 3),
        "r2": round(float(r2_score(y_true, y_pred_clipped)), 4),
    }


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_FILE}. Run `python 1_generate_data.py` first."
        )

    # ------------------------------------------------------------------
    # Step 1: Load raw data and run feature engineering
    # ------------------------------------------------------------------
    print("Loading dataset and engineering features...")
    raw_df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    df = build_features(raw_df, drop_na=True)
    print(f"Raw rows: {len(raw_df):,} -> Usable rows after 7-day lag warm-up: {len(df):,}")

    # ------------------------------------------------------------------
    # Step 2: CHRONOLOGICAL (Time-Based) Train / Test Split
    # ------------------------------------------------------------------
    # NEVER randomly shuffle time-series data! Random shuffling lets the model
    # see "tomorrow" while predicting "today" (data leakage -> fake high accuracy).
    # Instead, we pick a cutoff timestamp: train on the past, test on the future.
    unique_timestamps = np.sort(df["timestamp"].unique())
    split_idx = int(len(unique_timestamps) * TRAIN_RATIO)
    cutoff_ts = unique_timestamps[split_idx]

    train_df = df[df["timestamp"] < cutoff_ts].copy()
    test_df = df[df["timestamp"] >= cutoff_ts].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    print(
        f"\nTrain set: {len(train_df):,} rows "
        f"({train_df['timestamp'].min()} -> {train_df['timestamp'].max()})"
    )
    print(
        f"Test set : {len(test_df):,} rows "
        f"({test_df['timestamp'].min()} -> {test_df['timestamp'].max()})"
    )

    # ------------------------------------------------------------------
    # Step 3: Train & compare all 4 models
    # ------------------------------------------------------------------
    models = build_models()
    results = []
    fitted_models = {}

    print("\nTraining and evaluating models:")
    print("-" * 64)
    print(f"{'Model':<22} {'MAE':>10} {'RMSE':>10} {'R2':>10}")
    print("-" * 64)

    for name, pipeline in models.items():
        # .fit() teaches the preprocessor + model using ONLY training data
        pipeline.fit(X_train, y_train)
        # .predict() forecasts demand on the unseen future test set
        preds = np.clip(pipeline.predict(X_test), 0.0, None)
        scores = evaluate_predictions(y_test, preds)

        results.append({"model": name, **scores})
        fitted_models[name] = (pipeline, preds)

        print(f"{name:<22} {scores['mae']:>10.3f} {scores['rmse']:>10.3f} {scores['r2']:>10.4f}")

    print("-" * 64)

    # ------------------------------------------------------------------
    # Step 4: Select the best model (lowest MAE on unseen future test set)
    # ------------------------------------------------------------------
    best_result = min(results, key=lambda r: r["mae"])
    best_name = best_result["model"]
    best_pipeline, best_preds = fitted_models[best_name]
    print(f"\nBest model: {best_name} (MAE = {best_result['mae']} rides/hr, R2 = {best_result['r2']})")

    # Zone-level error breakdown so we can inspect where the model excels vs struggles
    test_eval = test_df[["timestamp", "zone", "weather", TARGET_COLUMN]].copy()
    test_eval["predicted"] = np.round(best_preds, 2)
    test_eval["abs_error"] = np.abs(test_eval[TARGET_COLUMN] - test_eval["predicted"])

    zone_metrics = {}
    print("\nPer-zone MAE (Best Model):")
    for zone, group in test_eval.groupby("zone"):
        z_mae = round(float(group["abs_error"].mean()), 3)
        z_mean = round(float(group[TARGET_COLUMN].mean()), 1)
        zone_metrics[str(zone)] = {"mae": z_mae, "avg_demand": z_mean}
        print(f"  {zone:<20} MAE = {z_mae:>6.3f}  (avg demand = {z_mean:>5.1f} rides/hr)")

    # ------------------------------------------------------------------
    # Step 5: Feature Importance (Permutation Importance on the test set)
    # ------------------------------------------------------------------
    # How it works: shuffle ONE feature column at a time and measure how much
    # worse the model's MAE gets. Big error jump = super important feature!
    print("\nCalculating permutation feature importance...")
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    importance_list = sorted(
        [
            {
                "feature": col,
                "importance": round(float(imp), 4),
            }
            for col, imp in zip(FEATURE_COLUMNS, perm.importances_mean)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    print("\nTop 10 most important features (MAE increase if shuffled):")
    for item in importance_list[:10]:
        print(f"  {item['feature']:<20} +{item['importance']:.4f} rides/hr")

    # ------------------------------------------------------------------
    # Step 6: Save the winning Pipeline and evaluation metadata
    # ------------------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_FILE)

    # Save last 7 days of test predictions (all zones) for dashboard visualization
    last_week_cutoff = test_eval["timestamp"].max() - pd.Timedelta(days=7)
    sample_preds = test_eval[test_eval["timestamp"] >= last_week_cutoff].copy()
    sample_preds["timestamp"] = sample_preds["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    # Save exact feature list & historical zone averages for UI/CLI convenience
    zone_baselines = (
        raw_df.groupby("zone")["demand"].mean().round(2).to_dict()
    )

    payload = {
        "best_model": best_name,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_range": [
            train_df["timestamp"].min().strftime("%Y-%m-%d %H:%M"),
            train_df["timestamp"].max().strftime("%Y-%m-%d %H:%M"),
        ],
        "test_range": [
            test_df["timestamp"].min().strftime("%Y-%m-%d %H:%M"),
            test_df["timestamp"].max().strftime("%Y-%m-%d %H:%M"),
        ],
        "model_comparison": results,
        "zone_metrics": zone_metrics,
        "zone_baselines": {str(k): float(v) for k, v in zone_baselines.items()},
        "feature_importance": importance_list,
        "feature_columns": FEATURE_COLUMNS,
        "sample_predictions": sample_preds[["timestamp", "zone", "weather", "demand", "predicted"]].to_dict(orient="records"),
    }
    METRICS_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nSaved trained model to: {MODEL_FILE}")
    print(f"Saved metrics & charts data to: {METRICS_FILE}")


if __name__ == "__main__":
    main()
