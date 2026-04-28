# ⚽ Football Injury Risk & Performance AI

An end-to-end machine-learning system that predicts **injury risk** (classification)
and **expected match rating** (regression) for football players, with a live
Streamlit dashboard for sports-science staff.

Built as a practical, production-shaped reference — synthetic data with realistic
relationships, time-aware splits, calibrated probabilities, and an interactive UI.

---

## Results

| Task | Model | Metric | Score |
|---|---|---|---|
| Injury risk | Calibrated Gradient Boosted Classifier | AUC-ROC | **0.884** |
| Injury risk | (calibration quality) | Brier score | **0.146** |
| Performance rating | Gradient Boosted Regressor | MAE | **0.59** / 10 |
| Performance rating | | R² | **0.35** |

Trained on 4,800 synthetic player-weeks (80 players × 60 weeks, 21% injury rate)
with a time-based train/test split — no leakage from future data.

### Sample plots

Per-player risk trajectory with actual injuries overlaid, plus feature importance:

![player trajectory](plots/player_0_trajectory.png)
![feature importance](plots/feature_importance.png)

---

## Project structure

```
football-injury-ai/
├── train.py            # Synthetic dataset + train both models
├── app.py              # Streamlit dashboard (live predictions)
├── visualise.py        # Trajectory & feature-importance plots
├── requirements.txt
├── plots/              # Example output PNGs
└── metrics.json        # Last training run results
```

---

## Quick start

```bash
git clone https://github.com/manny2341/football-injury-ai.git
cd football-injury-ai
pip install -r requirements.txt

python train.py          # generates dataset + trains models (~30s)
python visualise.py      # produces plots/
streamlit run app.py     # launches dashboard at http://localhost:8501
```

---

## How it works

### 1. Problem framing
- **Injury risk** — binary classification: will this player get injured in their next match?
- **Performance rating** — regression: predicted match rating on the 0–10 scale.

### 2. Features
Drawn from sports-science literature — workload, recovery, history, profile:

| Feature | Why it matters |
|---|---|
| `acwr` (acute:chronic workload ratio) | Strongest single injury predictor (Gabbett, 2016) — danger zone >1.5 |
| `minutes_7d` | Acute physical load |
| `chronic_load` (28d EWMA) | Fitness baseline |
| `sleep_7d`, `hrv_7d` | Recovery quality (autonomic, sleep) |
| `prior_injuries`, `days_since_injury` | History is the #1 individual risk factor |
| `age`, `position` | Non-linear age effects, role-specific load profiles |

### 3. Modelling choices
- **Calibrated** GBM classifier — so "30% risk" actually means 30% probability
  (matters more than raw accuracy for triage decisions)
- **Time-based split** — train on weeks 0–44, test on 45–59. Random shuffles
  leak future information about each player.
- **Class imbalance** — handled via the calibrated wrapper + isotonic regression.

### 4. Output system
The dashboard produces a per-player risk card with:
- Calibrated injury probability (0–100%)
- Expected match rating
- ACWR with sweet-spot/danger-zone interpretation
- Risk-banded recommendation (Low / Moderate / High)

---

## Limitations & honest framing

This is a **reference architecture**, not a production system:

- Trained on **synthetic data** — relationships are realistic but simulated
- For real deployment you'd need: GPS tracking, wellness questionnaires, medical
  records, and a season of historical labels
- R² of 0.35 on performance is the realistic ceiling — match ratings are inherently
  noisy (deflections, red cards, opposition strength)
- This is **decision support** for sports-science staff, not an autonomous selector
- Always pair model output with clinical judgment

---

## Extensions

- Swap synthetic data for **FBref + Transfermarkt** scrapes
- Add **Catapult/STATSports GPS** exports for real load metrics
- Replace classifier with **survival analysis** (Cox PH / Random Survival Forest)
  to predict *time-to-injury* not binary
- Hierarchical Bayesian model for per-player baselines
- Daily retraining + drift monitoring across pre-season / in-season / playoffs

---

## Tech stack

`scikit-learn` · `pandas` · `numpy` · `matplotlib` · `streamlit` · `joblib`

---

## License

MIT
