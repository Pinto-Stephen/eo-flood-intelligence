"""Phase 3 model: gradient-boosted flood likelihood per cell and horizon, scored on the held-out 2024 monsoon.

Train = 2023 + 2025 monsoons, test = 2024. Decision thresholds (model and baselines) are picked on out-of-fold
training predictions (fold = year), never on 2024.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve

ID_COLS = ["split", "valid_time", "issue_time", "cell_y", "cell_x", "flood_frac", "flooded"]


def load(cfg):
    return pd.read_pickle(Path(cfg["paths"]["data"]) / "features" / "table.pkl")


def feature_cols(df):
    return [c for c in df.columns if c not in ID_COLS]


def fit(X, y, seed=0):
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    ).fit(X, y)


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def scores(y, p, thr, prob=True):
    hit = p >= thr
    tp, fp, fn = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum()), int((~hit & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(
        pr_auc=round(float(average_precision_score(y, p)), 3),
        brier=round(float(brier_score_loss(y, np.clip(p, 0, 1))), 4) if prob else None,
        f1=round(2 * prec * rec / max(prec + rec, 1e-9), 3),
        precision=round(prec, 3),
        recall=round(rec, 3),
        threshold=round(thr, 4),
        base_rate=round(float(y.mean()), 3),
        n=len(y),
    )


def baselines(train, test):
    """Scores (higher = more likely flooded) for the three reference methods on a frame."""
    clim = train.groupby(["cell_y", "cell_x"])["flooded"].mean().rename("clim")  # training-period flood frequency per cell

    def score(df):
        return dict(
            persistence=df["prev_flood_frac"].fillna(0).to_numpy(),
            climatology=df[["cell_y", "cell_x"]].join(clim, on=["cell_y", "cell_x"])["clim"].fillna(0).to_numpy(),
            rain_rule=(df["rain_obs_3d_mm"].fillna(0) + df["rain_fc_mm"].fillna(0)).to_numpy(),
        )

    return score(train), score(test)


def run(cfg):
    df = load(cfg)
    cols = feature_cols(df)
    train, test = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    years = train.valid_time.dt.year.to_numpy()

    # out-of-fold training predictions (leave one monsoon out) to choose the decision threshold
    oof = np.zeros(len(train))
    for yr in np.unique(years):
        m = fit(train.loc[years != yr, cols], train.loc[years != yr, "flooded"])
        oof[years == yr] = m.predict_proba(train.loc[years == yr, cols])[:, 1]
    model = fit(train[cols], train["flooded"])
    p_test = model.predict_proba(test[cols])[:, 1]
    thr_model = best_f1_threshold(train["flooded"], oof)

    b_train, b_test = baselines(train, test)
    rows = []
    for h in cfg["horizons_h"]:
        sel_tr, sel_te = (train.horizon_h == h).to_numpy(), (test.horizon_h == h).to_numpy()
        y = test.loc[sel_te, "flooded"].to_numpy()
        rows.append(dict(horizon_h=h, method="model") | scores(y, p_test[sel_te], thr_model))
        for name in b_test:
            thr = best_f1_threshold(train.loc[sel_tr, "flooded"], b_train[name][sel_tr])
            rows.append(dict(horizon_h=h, method=name) | scores(y, b_test[name][sel_te], thr, prob=name != "rain_rule"))
    metrics = pd.DataFrame(rows)

    out = Path(cfg["paths"]["outputs"]) / "prediction"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics_2024.csv", index=False)
    test.assign(p_flood=p_test.astype("float32"))[
        ["valid_time", "issue_time", "horizon_h", "cell_y", "cell_x", "flood_frac", "flooded", "p_flood"]
    ].to_pickle(Path(cfg["paths"]["data"]) / "features" / "predictions_2024.pkl")
    (out / "model_info.json").write_text(
        json.dumps(
            dict(features=cols, threshold=thr_model, n_train=len(train), n_test=len(test), train_years=sorted(map(int, np.unique(years)))),
            indent=2,
        )
    )
    return metrics
