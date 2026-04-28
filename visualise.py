"""Generate trajectory plots for one player + feature importance."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
artifacts = joblib.load(ROOT / "models.joblib")
clf, reg, feats = artifacts["clf"], artifacts["reg"], artifacts["features"]

df = pd.read_csv(ROOT / "synthetic_dataset.csv")
df_enc = pd.get_dummies(df, columns=["position"], drop_first=True)
for f in feats:
    if f not in df_enc.columns:
        df_enc[f] = 0


def plot_player(pid: int, out: Path) -> None:
    p = df_enc[df_enc["player_id"] == pid].sort_values("week").copy()
    X = p[feats]
    p["risk"] = clf.predict_proba(X)[:, 1] * 100
    p["rating_pred"] = reg.predict(X)

    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(p["week"], p["risk"], color="crimson", linewidth=2)
    ax[0].axhline(35, ls="--", color="orange", label="High-risk threshold (35%)")
    ax[0].axhline(15, ls=":", color="gold", label="Moderate threshold (15%)")
    injuries = p[p["injured_next_match"] == 1]
    if len(injuries):
        ax[0].scatter(injuries["week"], injuries["risk"],
                      color="red", s=80, zorder=5, label="Actual injury", marker="x")
    ax[0].set_ylabel("Injury risk (%)")
    ax[0].set_title(f"Player #{pid} — risk & performance trajectory")
    ax[0].legend(loc="upper left")
    ax[0].grid(alpha=0.3)

    ax[1].plot(p["week"], p["rating_pred"], label="Predicted", color="steelblue", linewidth=2)
    ax[1].plot(p["week"], p["match_rating"], label="Actual", alpha=0.5, color="gray")
    ax[1].set_ylabel("Match rating (0–10)")
    ax[1].set_xlabel("Week")
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=110)
    print(f"  saved {out.name}")


def plot_importance(out: Path) -> None:
    importance = pd.Series(reg.feature_importances_, index=feats).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    importance.plot.barh(ax=ax, color="steelblue")
    ax.set_title("Performance regressor — feature importance")
    ax.set_xlabel("Gain")
    plt.tight_layout()
    plt.savefig(out, dpi=110)
    print(f"  saved {out.name}")


if __name__ == "__main__":
    out_dir = ROOT / "plots"
    out_dir.mkdir(exist_ok=True)
    plot_player(0, out_dir / "player_0_trajectory.png")
    plot_player(7, out_dir / "player_7_trajectory.png")
    plot_importance(out_dir / "feature_importance.png")
    print("done.")
