# Uber AI — City Demand Prediction

An interactive end-to-end Machine Learning web application that forecasts hourly Uber ride demand across 6 city neighborhoods (`Downtown`, `Airport`, `Tech Park`, `Nightlife District`, `Suburbs`, `University`).

## Highlights
- **Interactive Dark Web UI (`app.py`)** built with Streamlit & Altair:
  - Live what-if simulator with quick city scenario presets
  - Animated 6-zone SVG city demand radar
  - 24-hour demand forecast curve & weather impact comparison
  - `Hour × Day` demand heatmap & weekday vs weekend patterns
  - AI Analytics dashboard (Model leaderboard, Actual vs Predicted, Permutation Feature Importance)
  - Interactive *How It Works* learning page (`sin`/`cos` cyclical clock & data-leakage explainer)
- **End-to-End ML Pipeline (`scikit-learn`):**
  - Shared feature engineering (`2_features.py`) preventing training-serving skew
  - Leak-free lag (`1h`, `24h`, `168h`) and rolling average features (`shift(1)` before `rolling()`)
  - Chronological 80/20 train/test split (no random shuffling on time series)
  - `ColumnTransformer` + `Pipeline` bundling `StandardScaler`, `OneHotEncoder`, and regressor

## Model Performance (Unseen Future Test Set)

| Model | MAE (rides/hr) ↓ | RMSE (rides/hr) ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Baseline (Mean) | 16.871 | 21.483 | -0.0127 |
| Ridge Regression | 5.663 | 7.736 | 0.8687 |
| Random Forest | 4.870 | 6.849 | 0.8971 |
| **Gradient Boosting (Deployed)** | **4.672** | **6.389** | **0.9104** |

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To regenerate the dataset or retrain the model:

```bash
python 1_generate_data.py
python 3_train_model.py
python 4_predict.py --zone Nightlife_District --timestamp "2026-05-02 23:00" --weather Rain --event 1
```

## Deploy to Streamlit Community Cloud (Free)

1. Push this repository to GitHub (make sure `data/uber_demand.csv`, `models/uber_demand_model.joblib`, and `models/metrics.json` are included — total size < 2 MB).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select your GitHub repository, branch `main`, and main file path `app.py`.
4. Under **Advanced settings**, select **Python 3.12**.
5. Click **Deploy** — you'll get a public `https://*.streamlit.app` URL in ~2 minutes.

## Learn Every Line
See [`LEARNING_GUIDE.md`](./LEARNING_GUIDE.md) for a complete beginner-friendly walkthrough of every library, function, ML concept, and training detail.

*Note: Uses a realistic synthetic dataset (`17,280` hourly rows) for fast reproducibility and learning; can be swapped with real NYC TLC / Kaggle Uber pickup data.*
