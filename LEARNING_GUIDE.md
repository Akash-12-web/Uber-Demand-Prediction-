# Uber Demand Prediction — Complete Beginner-to-Pro Learning Guide

This guide explains **every concept, library, file, function, and key line of code** in your Uber Demand Prediction ML project so you can understand 100% of how it works and explain it confidently in interviews, college projects, or portfolios.

---

## 1. The Big Picture (What Problem Are We Solving?)

Uber wants to answer one question every hour for every neighborhood:

> **"How many people will request a ride in Zone X during Hour Y?"**

Because the answer is a **number** (e.g., `48 rides/hour`, not a category like "cat" or "dog"), this is a **Supervised Regression** problem — specifically a **spatio-temporal (space + time) time-series regression** problem.

```text
1_generate_data.py  ──▶  data/uber_demand.csv  (17,280 hourly rows across 6 zones)
         │
         ▼
   2_features.py    ──▶  Adds time signals (sin/cos) + past demand memory (lags & rolling means)
         │
         ▼
  3_train_model.py  ──▶  Time-based 80/20 split ─▶ Trains 4 models ─▶ Compares MAE / RMSE / R²
         │                                                          │
         ▼                                                          ▼
models/uber_demand_model.joblib                            models/metrics.json
         │                                                          │
         ▼                                                          ▼
   4_predict.py     (CLI predictions)                    app.py  (Interactive web dashboard)
```

---

## 2. Every Library We Used (And What Job Each One Does)

| Library | Type | Why We Need It |
| --- | --- | --- |
| `pathlib` | Python built-in | Builds safe file paths (`PROJECT_DIR / "data" / "uber_demand.csv"`) that work on Windows, Mac, and Linux. |
| `json` | Python built-in | Saves evaluation scores, feature importances, and sample predictions in a readable text file (`models/metrics.json`). |
| `argparse` | Python built-in | Lets `4_predict.py` accept command-line options like `--zone Tech_Park --weather Rain`. |
| `importlib` | Python built-in | Imports files whose names start with numbers (`2_features.py`, `4_predict.py`), because Python's normal `import 2_features` syntax doesn't allow leading digits. |
| **`numpy`** | Math library | Fast arrays, trig functions (`np.sin`, `np.cos`), exponentials (`np.exp`), random number generator (`np.random.default_rng`), and clipping negative predictions (`np.clip`). |
| **`pandas`** | Data tables | Loads CSVs into DataFrames (like Excel inside Python), handles timestamps (`pd.to_datetime`, `pd.date_range`), groups by zone (`groupby`), creates lags (`shift`), and rolling averages (`rolling`). |
| **`scikit-learn`** | Machine Learning | Provides preprocessing (`StandardScaler`, `OneHotEncoder`, `ColumnTransformer`), `Pipeline`, all 4 ML models, evaluation metrics (`MAE`, `RMSE`, `R²`), and `permutation_importance`. |
| **`joblib`** | Model saving | Saves the trained Python Pipeline object to disk (`uber_demand_model.joblib`) and loads it back instantly without retraining. |
| **`streamlit`** | Web UI | Turns `app.py` into an interactive browser dashboard with sliders, dropdowns, KPI cards, and tabs. |
| **`altair`** | Charts | Draws interactive hoverable line, bar, and area charts inside Streamlit. |

---

## 3. File-by-File, Line-by-Line Walkthrough

### File 1: `1_generate_data.py` — Building the Dataset

**Purpose:** Generates 120 consecutive days × 24 hours × 6 zones = **17,280 realistic rows** saved to `data/uber_demand.csv`.

Key code explained line by line:
- `ZONE_BASE_DEMAND`: Each zone has a baseline popularity (e.g., `Downtown = 42.0`, `Suburbs = 18.0`).
- `WEATHER_MULTIPLIER`: Rain (`1.32x`) and Storm (`1.55x`) multiply ride requests because fewer people walk or take bikes.
- `hourly_multiplier(zone, hour, is_weekend)`:
  ```python
  def peak(center: float, width: float) -> float:
      distance = min(abs(hour - center), 24 - abs(hour - center))
      return float(np.exp(-0.5 * (distance / width) ** 2))
  ```
  - This is a **Gaussian bell curve** centered on rush hour `center`.
  - `min(abs(hour - center), 24 - abs(hour - center))` wraps around midnight so `23:00` is recognized as only `1 hour` away from `00:00` (not 23 hours!).
  - Example: `Tech_Park` peaks at `9.0` (9 AM arrival) and `18.0` (6 PM departure) on weekdays, and drops almost to zero on weekends.
- `rng = np.random.default_rng(RANDOM_SEED)` (`42`): Fixes the random sequence so every time you run the script you get the exact same dataset (reproducibility).
- `if rng.random() < 0.20:`: Gives weather "stickiness" — real weather usually lasts several hours rather than changing randomly every 60 minutes.
- `actual_demand = int(rng.poisson(lam=expected_demand))`:
  - Real ride requests are random **non-negative integers** (you can't have `17.4` or `-3` riders!).
  - The **Poisson distribution** naturally models "how many events happen per hour" around an average rate `lam`.

---

### File 2: `2_features.py` — Feature Engineering (The Secret Sauce of ML)

Raw columns like `"2026-04-08 18:00:00"` and `"Rain"` cannot be multiplied inside math equations. **Feature engineering** turns raw data into smart numerical clues.

Putting this in a **shared file** ensures both training (`3_train_model.py`) and live prediction (`4_predict.py`, `app.py`) calculate features identically — preventing **training-serving skew**.

#### A) `add_time_features(df)`
- `out = df.copy()`: Always copy first so we don't accidentally overwrite the caller's DataFrame.
- `out["timestamp"].dt.hour` / `.dt.dayofweek` / `.dt.month`: Extracts integer time parts (`0..23`, `0=Mon..6=Sun`, `1..12`).
- `(out["day_of_week"] >= 5).astype(int)`: Creates a binary flag (`1` for Saturday/Sunday, `0` for Monday–Friday).
- **Cyclical encoding (`sin` and `cos`)**:
  ```python
  out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
  out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
  ```
  - Why? As raw numbers, `23` (11 PM) and `0` (midnight) look far apart (`23 - 0 = 23`), even though they are **1 hour apart**.
  - Placing hours around a circle (`2π` radians = full circle) puts `23:00` right next to `00:00`!

#### B) `add_lag_and_rolling_features(df)`
- `out.sort_values(["zone", "timestamp"])`: Guarantees rows are strictly in time order inside every zone.
- `grouped_demand = out.groupby("zone")["demand"]`: Keeps each zone's history completely separate so `Downtown`'s past demand never leaks into `Airport`'s row.
- **Lag features** (exact memory of past rides):
  - `lag_1h = grouped_demand.shift(1)` → demand 1 hour ago
  - `lag_24h = grouped_demand.shift(24)` → demand same hour yesterday
  - `lag_168h = grouped_demand.shift(168)` → demand same hour **last week** (`7 × 24 = 168`)
- **Rolling averages** (smoothed recent trend):
  ```python
  lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
  ```
  - **CRITICAL:** Notice `.shift(1)` comes **BEFORE** `.rolling(...)`!
  - Without `.shift(1)`, the 3-hour average would include the current hour's `demand` — the exact answer we are trying to predict! That bug is called **data leakage** (cheating during training) and ruins real-world performance.
- `dropna(...)`: The first 168 hours (first 7 days) of each zone don't have a "last week" value yet, so we drop those warm-up rows (`17,280 → 16,272` usable rows).

---

### File 3: `3_train_model.py` — Training, Comparing & Saving Models

#### Step 1: Chronological Train / Test Split (Never Shuffle Time Series!)
```python
unique_timestamps = np.sort(df["timestamp"].unique())
split_idx = int(len(unique_timestamps) * 0.80)
cutoff_ts = unique_timestamps[split_idx]
train_df = df[df["timestamp"] < cutoff_ts].copy()
test_df = df[df["timestamp"] >= cutoff_ts].copy()
```
- **Why not `train_test_split(..., shuffle=True)`?** If you shuffle randomly, the model trains on April 20th and gets tested on April 19th — peeking into the future!
- Our chronological split trains on **Jan 8 → Apr 8 (13,014 rows)** and tests on **unseen future Apr 8 → Apr 30 (3,258 rows)** — just like real deployment.

#### Step 2: Preprocessing inside a `ColumnTransformer` + `Pipeline`
```python
ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ],
    remainder="drop",
)
```
- **`StandardScaler()`**: Shifts every numeric column to `mean = 0, std = 1` so large numbers (like `lag_168h ≈ 90`) don't drown out small numbers (like `hour_sin ∈ [-1, 1]`). Crucial for linear models like Ridge!
- **`OneHotEncoder(handle_unknown="ignore", sparse_output=False)`**: Converts text columns like `weather = "Rain"` into binary columns (`weather_Clear=0, weather_Cloudy=0, weather_Rain=1, weather_Storm=0`). `handle_unknown="ignore"` prevents crashes if a brand-new category ever appears later.
- **`Pipeline`**: Bundles `preprocessor` + `model` into **one single object**. Calling `pipeline.fit(X_train, y_train)` computes scaling stats **only from training data** — zero leakage!

#### Step 3: How Each of Our 4 Models Works ("Training Under the Hood")
1. **`DummyRegressor(strategy="mean")`** (`Baseline (Mean)`):
   - Ignores all features and always predicts the average training demand.
   - Gives us the "floor" — if a fancy AI can't beat this, something is broken!
2. **`Ridge(alpha=1.0)`** (`Ridge Regression`):
   - Learns a weighted sum: `y = w₁x₁ + w₂x₂ + ... + b` that minimizes squared prediction error.
   - `alpha=1.0` adds an **L2 penalty** that keeps weights small so the model generalizes better instead of overfitting noise.
   - Weakness: Can only model straight-line (additive) effects — it struggles with complex interactions like *"Nightlife_District + Saturday + 11 PM + Rain = massive spike!"*
3. **`RandomForestRegressor(n_estimators=150, max_depth=14, ...)`**:
   - Builds **150 independent decision trees** using random subsets of rows and features, then **averages** all 150 predictions ("bagging").
   - Decision trees naturally learn `IF/ELSE` rules for interactions (`IF zone == Tech_Park AND is_weekend == 1 THEN low demand`).
4. **`HistGradientBoostingRegressor(max_iter=250, max_depth=7, learning_rate=0.05, ...)`**:
   - Same modern algorithm family as **XGBoost & LightGBM**!
   - Instead of building trees independently, it builds up to **250 trees sequentially**. Tree #1 makes rough predictions; Tree #2 studies the **errors (residuals)** of Tree #1 and learns to fix them; Tree #3 fixes the remaining errors of #1+#2; and so on, each scaled gently by `learning_rate=0.05`.
   - "Hist" groups numeric features into fast bins (histograms), making training super fast!

#### Step 4: Evaluation Metrics
- **MAE (Mean Absolute Error)**: Average miss in rides/hour. Easy to interpret — `MAE = 4.67` means "on average, we are off by ~4.7 rides/hour."
- **RMSE (Root Mean Squared Error)**: Squares each error before averaging, then takes the square root. Penalizes big mistakes (being off by 30 rides during a surge) much more heavily than small ones.
- **R² (R-squared)**: Fraction of demand variation explained by the model. `1.0` = perfect, `0.0` = same as guessing the average, negative = worse than guessing the average!

#### Step 5: Actual Results from Our Run

| Model | MAE (rides/hr) ↓ | RMSE (rides/hr) ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Baseline (Mean) | 16.871 | 21.483 | -0.0127 |
| Ridge Regression | 5.663 | 7.736 | 0.8687 |
| Random Forest | 4.870 | 6.849 | 0.8971 |
| **Gradient Boosting (Winner)** | **4.672** | **6.389** | **0.9104** |

Our Gradient Boosting model cut error by **72%** compared to the baseline (`16.87 → 4.67 rides/hr`) and explained **91.0%** of variance on completely unseen future days!

**Per-zone MAE (Gradient Boosting):**
- `Suburbs`: `3.486` (avg `13.7` rides/hr)
- `Nightlife_District`: `3.647` (avg `14.9` rides/hr)
- `Tech_Park`: `4.074` (avg `19.4` rides/hr)
- `University`: `4.104` (avg `19.2` rides/hr)
- `Airport`: `6.348` (avg `47.7` rides/hr)
- `Downtown`: `6.374` (avg `45.7` rides/hr)

*(Busier zones naturally have slightly larger absolute errors because random Poisson noise grows with volume: standard deviation = $\sqrt{\text{demand}}$!)*

#### Step 6: Permutation Feature Importance (Why Did the Model Predict That?)
`permutation_importance` takes the unseen test set, **scrambles one column at a time**, and checks how much worse MAE gets:
1. `lag_168h` (`+6.34` rides/hr worse if shuffled!) — Same hour **last week** is the #1 clue!
2. `lag_1h` (`+3.22`) — Recent momentum 1 hour ago
3. `weather` (`+1.31`) — Rain/Storm pushes riders into Ubers
4. `zone` (`+0.54`) — Distinct neighborhood personality
5. `rolling_mean_24h` (`+0.44`)
6. `lag_24h` (`+0.41`)
7. `hour_cos` (`+0.39`) & `hour_sin` (`+0.32`) — Cyclical time of day
8. `rolling_mean_3h` (`+0.17`)
9. `day_of_week` (`+0.11`)

> **Cool Real-World Example:** When we predicted `Tech_Park` on **Monday at 09:00**, `lag_24h` (Sunday 9 AM) was only `4.25`, while `lag_168h` (last Monday 9 AM) was `49.0`! Because the model learned `lag_168h` matters most, it accurately predicted **`~48 rides/hr`** instead of being fooled by a quiet Sunday morning.

#### Step 7: Saving with `joblib`
- `joblib.dump(best_pipeline, MODEL_FILE)` saves the entire fitted Pipeline (`StandardScaler` + `OneHotEncoder` + `HistGradientBoostingRegressor`) into `models/uber_demand_model.joblib`.

---

### File 4: `4_predict.py` — Making Predictions on New Scenarios

1. Parses user flags (`--zone`, `--timestamp`, `--weather`, `--temp`, `--holiday`, `--event`).
2. Loads `models/uber_demand_model.joblib` via `joblib.load(...)`.
3. `estimate_historical_lags(...)` looks up the exact past demand if available (or recent matching weekday+hour averages when predicting far into the future). *In a real Uber production system, this step queries a real-time database of rides from the last 1h, 24h, and 168h.*
4. Calls `add_time_features(row)` from `2_features.py` so `sin/cos` encoding is 100% identical to training.
5. Runs `model.predict(row[FEATURE_COLUMNS])[0]`, clips at `0`, and converts the ratio `predicted / zone_avg` into a human-friendly surge label (`LOW`, `MODERATE`, `HIGH`, `SURGE ALERT`).

---

### File 5: `app.py` — Interactive Streamlit Dashboard

- `@st.cache_resource` keeps the ML model loaded in memory across clicks (so predictions feel instant!).
- `@st.cache_data` caches the CSV and `metrics.json`.
- Sidebar controls pass your selections into `predict_single(...)` and update 4 KPI cards + a 24-hour forecast area chart (plus tabs for Model Comparison, Actual vs Predicted, and Feature Importance).

---

## 4. How to Run Everything Yourself

Open PowerShell in the project folder:

```powershell
cd C:\Users\akash\.gemini\antigravity\scratch\uber-demand-prediction

# Step 1: Generate the dataset
& "C:\Users\akash\AppData\Local\Programs\Python\Python312\python.exe" 1_generate_data.py

# Step 2: Train, compare, evaluate, and save the best AI model
& "C:\Users\akash\AppData\Local\Programs\Python\Python312\python.exe" 3_train_model.py

# Step 3: Predict from the command line
& "C:\Users\akash\AppData\Local\Programs\Python\Python312\python.exe" 4_predict.py --zone Nightlife_District --timestamp "2026-05-02 23:00" --weather Rain --event 1

# Step 4: Launch the interactive web dashboard
& "C:\Users\akash\AppData\Local\Programs\Python\Python312\python.exe" -m streamlit run app.py
```

---

## 5. Next Level Upgrades (Using Real Data!)

Right now the dataset is **synthetic** (simulated), which is ideal for learning because you know the true patterns. To upgrade this into a portfolio-grade project with real data:
1. Download a public dataset (e.g., **NYC TLC Yellow/FHV Taxi Trip Records** or Kaggle's **Uber Pickups in New York City**).
2. Aggregate trips into hourly counts per zone (`timestamp`, `zone`, `demand`) and join historical hourly weather data (`weather`, `temperature_c`).
3. Replace `data/uber_demand.csv` and re-run `3_train_model.py` — the entire feature engineering, training, evaluation, prediction, and dashboard pipeline works out of the box!
4. Try **hyperparameter tuning** (`RandomizedSearchCV` with `TimeSeriesSplit`) or add **XGBoost / LightGBM** to `build_models()`.
