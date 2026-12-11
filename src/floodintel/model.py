"""Phase 3 model: gradient-boosted flood likelihood per cell and horizon, scored on the held-out 2024 monsoon.

Train = 2023 + 2025 monsoons, test = 2024. Decision thresholds (model and baselines) are picked on out-of-fold
training predictions (fold = year), never on 2024.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve

ID_COLS = ["split", "valid_time", "issue_time", "cell_y", "cell_x", "flood_frac", "flooded"]


def load(cfg):
    return pd.read_pickle(Path(cfg["paths"]["data"]) / "features" / cfg["model"]["table"])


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

    # conditional skill: onset = cells dry at the last pass (which of them flood?), recession = cells wet at the last
    # pass (which stay flooded?). Pooling the two would score anything persistence-like backwards.
    cond_rows = []
    prev = test["prev_flood_frac"].to_numpy()
    known, prev_wet = np.isfinite(prev), prev > cfg["labels"]["flood_frac_min"]
    for case, mask in (("onset", known & ~prev_wet), ("recession", known & prev_wet)):
        for h in cfg["horizons_h"]:
            sel = mask & (test.horizon_h == h).to_numpy()
            y = test.loc[sel, "flooded"].to_numpy()
            for name, p in [("model", p_test)] + list(b_test.items()):
                cond_rows.append(
                    dict(
                        case=case,
                        horizon_h=h,
                        method=name,
                        pr_auc=round(float(average_precision_score(y, p[sel])), 3),
                        base_rate=round(float(y.mean()), 3),
                        n=int(sel.sum()),
                    )
                )

    out = Path(cfg["paths"]["outputs"]) / "prediction"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics_2024.csv", index=False)
    pd.DataFrame(cond_rows).to_csv(out / "metrics_onset_recession_2024.csv", index=False)
    models = Path(cfg["paths"]["data"]) / "models"
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, features=cols, threshold=thr_model), models / f"model_{cfg['model']['tag']}.joblib")
    test.assign(p_flood=p_test.astype("float32"))[
        ["valid_time", "issue_time", "horizon_h", "cell_y", "cell_x", "flood_frac", "flooded", "p_flood"]
    ].to_pickle(Path(cfg["paths"]["data"]) / "features" / "predictions_2024.pkl")
    (out / "model_info.json").write_text(
        json.dumps(
            dict(
                tag=cfg["model"]["tag"],
                table=cfg["model"]["table"],
                features=cols,
                threshold=thr_model,
                n_train=len(train),
                n_test=len(test),
                train_years=sorted(map(int, np.unique(years))),
            ),
            indent=2,
        )
    )
    return metrics


# ---------------------------------------------------------------- evidence: figures, uncertainty, exposure
def _scene_bootstrap_ap(valid, y, scores, n_boot=200, seed=0):
    """95 % interval of average precision, resampling whole scenes (cells within a scene are correlated)."""
    rng = np.random.default_rng(seed)
    scenes = np.unique(valid)
    idx = {s: np.where(valid == s)[0] for s in scenes}
    out = {k: [] for k in scores}
    for _ in range(n_boot):
        rows = np.concatenate([idx[s] for s in rng.choice(scenes, len(scenes))])
        if y[rows].sum() == 0:
            continue
        for k, p in scores.items():
            out[k].append(average_precision_score(y[rows], p[rows]))
    if len(out) == 2:  # paired difference: both scored on the same resampled scenes
        a_, b_ = out.values()
        out["diff"] = np.subtract(a_, b_)
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in out.items()}


def evidence(cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import xarray as xr
    from sklearn.calibration import calibration_curve

    from . import fetch

    out = Path(cfg["paths"]["outputs"]) / "prediction"
    data = Path(cfg["paths"]["data"])
    metrics = pd.read_csv(out / "metrics_2024.csv")
    info = json.loads((out / "model_info.json").read_text())
    preds = pd.read_pickle(data / "features" / "predictions_2024.pkl")
    table = load(cfg)
    test = table[table.split == "test"].reset_index(drop=True)
    assert len(test) == len(preds)
    _, b_test = baselines(table[table.split == "train"], test)
    colors = dict(model="#E66100", persistence="#13246E", climatology="#6F8CF8", rain_rule="#6FC4A0")

    # 1. skill by horizon
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for meth, g in metrics.groupby("method"):
        ax.plot(g.horizon_h, g.pr_auc, marker="o", lw=2.4 if meth == "model" else 1.6, color=colors[meth], label=meth.replace("_", " "))
    ax.plot(metrics.horizon_h.unique(), metrics.groupby("horizon_h").base_rate.first(), ls=":", color="grey", label="base rate (no skill)")
    ax.set(xlabel="forecast horizon (h)", ylabel="PR-AUC on 2024 hold-out", xticks=cfg["horizons_h"], ylim=(0, None))
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.2), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "pr_auc_by_horizon.png", dpi=150)
    plt.close(fig)

    # 2. reliability
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for h in cfg["horizons_h"]:
        sel = preds.horizon_h == h
        fy, fx = calibration_curve(preds.flooded[sel], preds.p_flood[sel], n_bins=10, strategy="quantile")
        ax.plot(fx, fy, marker=".", label=f"+{h} h")
    ax.plot([0, 1], [0, 1], ls=":", color="grey")
    ax.set(xlabel="predicted likelihood", ylabel="observed flooded fraction", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=150)
    plt.close(fig)

    # 3. scene-block bootstrap intervals
    rows = []
    for h in cfg["horizons_h"]:
        sel = (test.horizon_h == h).to_numpy()
        ci = _scene_bootstrap_ap(
            test.valid_time.to_numpy()[sel],
            test.flooded.to_numpy()[sel],
            dict(model=preds.p_flood.to_numpy()[sel], persistence=b_test["persistence"][sel]),
        )
        rows.append(
            dict(
                horizon_h=h,
                model_lo=ci["model"][0],
                model_hi=ci["model"][1],
                persistence_lo=ci["persistence"][0],
                persistence_hi=ci["persistence"][1],
                diff_lo=ci["diff"][0],
                diff_hi=ci["diff"][1],
            )
        )
    pd.DataFrame(rows).round(3).to_csv(out / "bootstrap_pr_auc_2024.csv", index=False)

    # 4. likelihood maps for the demo scene
    lab = xr.open_dataset(data / "labels" / "labels.nc").load()
    vt = preds.valid_time.unique()
    target = vt[np.argmin(abs(pd.to_datetime(vt) - pd.Timestamp(cfg["demo"]["valid_time"])))]
    sub = preds[preds.valid_time == target]
    shape = (lab.sizes["y"], lab.sizes["x"])
    ext = np.array([lab.x.min(), lab.x.max(), lab.y.min(), lab.y.max()]) / 1000

    def grid(col, g):
        a = np.full(shape, np.nan)
        a[g.cell_y, g.cell_x] = g[col]
        return a

    panels = [("OBSERVED flood fraction", grid("flood_frac", sub[sub.horizon_h == 24]), "Reds")]
    for h in (72, 24):
        g = sub[sub.horizon_h == h]
        panels.append((f"PREDICTED +{h} h (issued {g.issue_time.iloc[0]:%d %b %H:%M})", grid("p_flood", g), "Oranges"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.0), layout="constrained")
    for ax, (title, a, cmap) in zip(axs, panels, strict=True):
        ax.set_facecolor("#DADDE6")
        im = ax.imshow(a, extent=ext, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=0.8, label="fraction / likelihood")
    fig.suptitle(f"Valid time {pd.Timestamp(target):%d %b %Y %H:%M} UTC (2024 hold-out). Predictions are experimental.", fontsize=11)
    fig.savefig(out / f"likelihood_{pd.Timestamp(target):%Y-%m-%d}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. exposure: built-up and cropland inside observed (30 m) and predicted (+24 h, above threshold) flooding
    date, orbit = cfg["detection"]["events"][-1]
    classes = fetch.read_raster(data / "detection" / f"flood_classes_{date}_o{orbit}.tif")
    wc = fetch.load("worldcover", cfg, "2000-01-01", "2030-01-01", cfg["detection"]["resolution_m"])["map"].isel(time=-1)
    wc = wc.rio.write_crs(cfg["crs"]).rio.reproject_match(classes).values
    px = cfg["detection"]["resolution_m"] ** 2 / 1e6
    flood = classes.values == 2
    g24 = sub[sub.horizon_h == 24].merge(
        test[["valid_time", "horizon_h", "cell_y", "cell_x", "frac_builtup", "frac_cropland"]],
        on=["valid_time", "horizon_h", "cell_y", "cell_x"],
    )
    hot = g24[g24.p_flood >= info["threshold"]]
    cell_km2 = (cfg["labels"]["resolution_m"] * cfg["labels"]["cell_factor"]) ** 2 / 1e6
    exposure = dict(
        observed=dict(
            date=date,
            flood_km2=round(float(flood.sum() * px), 1),
            builtup_km2=round(float((flood & (wc == 50)).sum() * px), 2),
            cropland_km2=round(float((flood & (wc == 40)).sum() * px), 1),
        ),
        predicted_24h=dict(
            valid_time=str(pd.Timestamp(target)),
            cells_above_threshold=len(hot),
            area_km2=round(len(hot) * cell_km2, 1),
            builtup_km2=round(float(hot.frac_builtup.sum() * cell_km2), 2),
            cropland_km2=round(float(hot.frac_cropland.sum() * cell_km2), 1),
        ),
        note="ESA WorldCover 2021: 50 built-up, 40 cropland. Predicted exposure sums 960 m cells above the decision threshold.",
    )
    (out / "exposure.json").write_text(json.dumps(exposure, indent=2))
    return exposure


# ---------------------------------------------------------------- feature-group ablation (training years only)
GROUPS = dict(
    persistence=["prev_flood_frac", "prev_flood_age_h", "max_flood_frac_30d"],
    neighbourhood=["nbr3_flood_frac", "nbr7_flood_frac", "dist_prev_flood_km"],
    rain_observed=["rain_obs_1d_mm", "rain_obs_3d_mm", "rain_obs_7d_mm", "rain_obs_14d_mm", "rain_obs_days_missing"],
    rain_upstream=["rain_up_3d_mm", "rain_up_7d_mm"],
    rain_forecast=["rain_fc_mm", "gfs_lead_h"],
    river=["discharge_fc", "discharge_ratio", "glofas_lead_h"],
    soil=["soil_moisture", "soil_moisture_age_h"],
    terrain=["elev_m", "slope_deg", "hand_m", "dist_water_km", "jrc_occurrence"],
    land_cover=["frac_cropland", "frac_builtup", "frac_tree", "frac_wetland"],
)


def oof_pr_auc(train, cols, seed=0):
    """Leave-one-monsoon-out PR-AUC on the training years: never touches the 2024 test monsoon."""
    years = train.valid_time.dt.year.to_numpy()
    oof = np.zeros(len(train))
    for yr in np.unique(years):
        m = fit(train.loc[years != yr, cols], train.loc[years != yr, "flooded"], seed)
        oof[years == yr] = m.predict_proba(train.loc[years == yr, cols])[:, 1]
    return float(average_precision_score(train["flooded"], oof))


def ablation(cfg):
    train = load(cfg).query("split == 'train'").reset_index(drop=True)
    cols = feature_cols(train)
    rows = [dict(dropped="none (all features)", oof_pr_auc=oof_pr_auc(train, cols))]
    for g, feats in GROUPS.items():
        present = [c for c in feats if c in cols]
        if present:
            rows.append(dict(dropped=g, oof_pr_auc=oof_pr_auc(train, [c for c in cols if c not in present])))
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res["change_vs_all"] = res.oof_pr_auc - res.oof_pr_auc.iloc[0]
    out = Path(cfg["paths"]["outputs"]) / "prediction" / f"ablation_{cfg['model']['tag']}.csv"
    res.round(4).to_csv(out, index=False)
    return res
