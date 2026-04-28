"""
Football injury risk + performance prediction.
Generates a realistic synthetic dataset, trains both models, evaluates,
saves artifacts, and runs sample predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "models.joblib"
METRICS = ROOT / "metrics.json"
DATA_CSV = ROOT / "synthetic_dataset.csv"

rng = np.random.default_rng(42)


def make_dataset(n_players: int = 80, n_weeks: int = 60) -> pd.DataFrame:
    rows = []
    for pid in range(n_players):
        age = int(rng.integers(18, 36))
        position = rng.choice(["GK", "DEF", "MID", "FWD"], p=[0.1, 0.35, 0.35, 0.2])
        injury_proneness = float(rng.beta(2, 8))
        skill = float(rng.normal(6.5, 0.8))
        prior_injuries = int(rng.poisson(1.5))
        days_since_injury = int(rng.integers(30, 400))
        chronic_load = float(rng.normal(2500, 400))

        for wk in range(n_weeks):
            congestion = rng.random() < 0.2
            acute_load = chronic_load * rng.normal(1.0, 0.15) * (1.4 if congestion else 1.0)
            chronic_load = 0.9 * chronic_load + 0.1 * acute_load

            minutes_7d = float(np.clip(rng.normal(180 if congestion else 110, 30), 0, 270))
            sleep_7d = float(np.clip(rng.normal(7.3, 0.6), 4, 9.5))
            hrv_7d = float(np.clip(rng.normal(65 - (age - 25) * 0.4, 8), 30, 100))
            days_rest = int(rng.integers(2, 8))
            acwr = acute_load / max(chronic_load, 1)

            risk_logit = (
                -3.2
                + 2.0 * max(acwr - 1.3, 0)
                + 0.04 * (age - 25)
                + 0.15 * prior_injuries
                + 0.6 * (minutes_7d > 240)
                - 0.15 * (sleep_7d - 7)
                - 0.02 * (hrv_7d - 60)
                + 4.0 * injury_proneness
                - 0.005 * min(days_since_injury, 200)
            )
            p_injury = 1 / (1 + np.exp(-risk_logit))
            injured = bool(rng.random() < p_injury)

            perf = (
                skill
                - 0.8 * max(acwr - 1.3, 0)
                + 0.2 * (sleep_7d - 7)
                + 0.01 * (hrv_7d - 60)
                - 0.003 * max(minutes_7d - 200, 0)
                - 0.03 * max(age - 30, 0)
                + rng.normal(0, 0.4)
            )
            perf = float(np.clip(perf, 1, 10))

            rows.append(
                {
                    "player_id": pid,
                    "week": wk,
                    "age": age,
                    "position": position,
                    "minutes_7d": minutes_7d,
                    "acute_load": acute_load,
                    "chronic_load": chronic_load,
                    "acwr": acwr,
                    "sleep_7d": sleep_7d,
                    "hrv_7d": hrv_7d,
                    "days_rest": days_rest,
                    "prior_injuries": prior_injuries,
                    "days_since_injury": days_since_injury,
                    "injured_next_match": int(injured),
                    "match_rating": perf,
                }
            )

            if injured:
                days_since_injury = 0
                prior_injuries += 1
            else:
                days_since_injury += 7

    return pd.DataFrame(rows)


def main() -> None:
    print("→ Generating synthetic dataset…")
    df = make_dataset()
    df.to_csv(DATA_CSV, index=False)
    df_enc = pd.get_dummies(df, columns=["position"], drop_first=True)

    print(f"  {len(df_enc):,} rows · {df_enc['injured_next_match'].mean():.2%} injury rate")

    # Time-based split (no leakage)
    train = df_enc[df_enc["week"] < 45]
    test = df_enc[df_enc["week"] >= 45]

    feature_cols = [
        c
        for c in df_enc.columns
        if c not in ("player_id", "week", "injured_next_match", "match_rating")
    ]
    X_train, X_test = train[feature_cols], test[feature_cols]

    # ---- Injury classifier ----
    print("→ Training injury risk classifier (calibrated GBM)…")
    y_tr_clf, y_te_clf = train["injured_next_match"], test["injured_next_match"]
    base_clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42)
    clf = CalibratedClassifierCV(base_clf, method="isotonic", cv=5)
    clf.fit(X_train, y_tr_clf)
    probs = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_te_clf, probs)
    brier = brier_score_loss(y_te_clf, probs)
    print(f"  AUC = {auc:.3f} · Brier = {brier:.3f}")

    # ---- Performance regressor ----
    print("→ Training performance regressor (GBM)…")
    y_tr_reg, y_te_reg = train["match_rating"], test["match_rating"]
    reg = GradientBoostingRegressor(n_estimators=300, max_depth=4, random_state=42)
    reg.fit(X_train, y_tr_reg)
    preds = reg.predict(X_test)
    mae = mean_absolute_error(y_te_reg, preds)
    r2 = r2_score(y_te_reg, preds)
    print(f"  MAE = {mae:.3f} · R² = {r2:.3f}")

    # ---- Persist ----
    joblib.dump({"clf": clf, "reg": reg, "features": feature_cols}, ARTIFACTS)
    METRICS.write_text(
        json.dumps(
            {"auc": auc, "brier": brier, "mae": mae, "r2": r2, "n_features": len(feature_cols)},
            indent=2,
        )
    )
    print(f"→ Saved {ARTIFACTS.name} and {METRICS.name}")

    # ---- Sample predictions ----
    print("\n=== Sample predictions (test set) ===")
    sample = test.sample(5, random_state=1)
    sample_X = sample[feature_cols]
    sample_risk = clf.predict_proba(sample_X)[:, 1] * 100
    sample_perf = reg.predict(sample_X)
    for (pid, wk), risk, perf, actual_inj, actual_perf in zip(
        zip(sample["player_id"], sample["week"]),
        sample_risk,
        sample_perf,
        sample["injured_next_match"],
        sample["match_rating"],
    ):
        band = "HIGH" if risk > 35 else ("MOD" if risk > 15 else "LOW")
        print(
            f"  Player #{pid:>2} wk{wk:>2} → risk {risk:5.1f}% [{band}] "
            f"· rating {perf:.2f} (actual injured={actual_inj}, rating={actual_perf:.2f})"
        )


if __name__ == "__main__":
    main()
