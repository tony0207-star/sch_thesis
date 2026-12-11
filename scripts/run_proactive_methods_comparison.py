"""Five causal proactive-warning experiments with resumable outer-fold checkpoints.

The existing test split is excluded immediately and never scored. Thresholds
for new methods are calibrated only on an inner chronological holdout.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

import build_online_features as fb
from train_proactive_early_warning_models import encode_frame

ROOT = Path(__file__).resolve().parents[1]
DATA = fb.OUT / "enhanced_main_samples.csv.gz"
SPLITS = ROOT / "data/processed/modeling/realtime_running_high_20241007_20261002_v1/date_split.csv"
BASE_SCORES = ROOT / "outputs/experiments/rolling_validation_proactive_rf_v1/rolling_validation_scores.csv.gz"
OUT = ROOT / "outputs/experiments/proactive_methods_comparison_v1"
LABEL = "crash_main_running_high_10m_30"
BASE = fb.BASE_FEATURES
ALL = fb.FEATURE_FIELDS
ENERGY = [
    "energy_acceleration_fade", "energy_price_volume_divergence",
    "energy_price_turnover_divergence", "energy_failed_high_age",
    "energy_failed_high_activity", "energy_vwap_rejection",
    "energy_vwap_momentum_fade", "energy_turnover_momentum_gap",
]
META = ["dataset_split", "ticker", "trading_date", "bar_timestamp_et", "prediction_time_et",
        "current_drawdown_from_running_high", "proactive_early_warning_eligible",
        LABEL, "main_first_hit_bar_timestamp_et", "main_label_status"]
STATE_MIN_ROWS = 5000
STATE_MIN_POS = 100
FAR_CAP = .05
SEED = 41

def get_folds():
    split = pd.read_csv(SPLITS, dtype=str)
    tr = split.loc[split.dataset_split.eq("train"), "trading_date"].tolist()
    va = split.loc[split.dataset_split.eq("validation"), "trading_date"].tolist()
    return [
        ("rolling_1", tr[:240], tr[240:295]),
        ("rolling_2", tr[:295], tr[295:]),
        ("original_validation", tr, va),
    ]

def add_energy_features(d):
    r = pd.to_numeric(d.return_1m, errors="coerce")
    a = pd.to_numeric(d.return_acceleration_1m, errors="coerce")
    vc = pd.to_numeric(d.volume_change_1m, errors="coerce")
    tvc = pd.to_numeric(d.trading_value_change_1m, errors="coerce")
    failed = pd.to_numeric(d.failed_high_update_3m, errors="coerce")
    age = pd.to_numeric(d.high_update_age_minutes, errors="coerce")
    relvol = pd.to_numeric(d.relative_volume_5m, errors="coerce")
    bvw = pd.to_numeric(d.bar_vwap_deviation, errors="coerce")
    cvw = pd.to_numeric(d.cumulative_vwap_deviation, errors="coerce")
    bvw3 = pd.to_numeric(d.bar_vwap_change_3m, errors="coerce")
    tvr = pd.to_numeric(d.trading_value_ratio_5m, errors="coerce")
    d["energy_acceleration_fade"] = (-a).clip(lower=0)
    d["energy_price_volume_divergence"] = ((r > 0) & (vc < 0)).astype(float).where(r.notna() & vc.notna())
    d["energy_price_turnover_divergence"] = ((r > 0) & (tvc < 0)).astype(float).where(r.notna() & tvc.notna())
    d["energy_failed_high_age"] = failed * age
    d["energy_failed_high_activity"] = failed * relvol
    d["energy_vwap_rejection"] = bvw - cvw
    d["energy_vwap_momentum_fade"] = bvw - bvw3
    d["energy_turnover_momentum_gap"] = tvc - (tvr - 1.0)
    return d

def metric_for_threshold(d, score, target, threshold):
    z = d[["ticker", "trading_date", "prediction_time_et", "main_first_hit_bar_timestamp_et"]].copy()
    z["y"] = np.asarray(target, dtype=np.int8)
    z["score"] = np.asarray(score, dtype=float)
    z["alert"] = z.score >= threshold
    z["success"] = z.alert & z.y.eq(1)
    ev = z.groupby(["ticker", "trading_date"], sort=False).agg(
        positive=("y", "max"), alert=("alert", "max"), success=("success", "max"))
    pos = ev.positive.astype(bool)
    detected = int((pos & ev.success.astype(bool)).sum())
    false = int((ev.alert.astype(bool) & ~ev.success.astype(bool)).sum())
    n_alert = int(z.alert.sum())
    tp = int((z.alert & z.y.eq(1)).sum())
    precision = tp / n_alert if n_alert else 0.
    recall = tp / int(z.y.sum()) if z.y.sum() else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    lead_values=[]
    for (_, _), g in z.assign(alert=z.alert).groupby(["ticker","trading_date"],sort=False):
        alerted=g[g.alert]
        if alerted.empty: continue
        good=alerted[alerted.y.eq(1)]
        hits=pd.to_datetime(g.loc[(g.y.eq(1)) & g.main_first_hit_bar_timestamp_et.fillna("").ne(""),
                                  "main_first_hit_bar_timestamp_et"],utc=True,errors="coerce")
        if len(good) and hits.notna().any():
            at=pd.to_datetime(good.iloc[0].prediction_time_et,utc=True)
            hit=hits.min()
            if at<=hit: lead_values.append((hit-at).total_seconds()/60)
    y = z.y.to_numpy()
    return {
        "rows": len(z), "positive_rows": int(y.sum()),
        "pr_auc": float(average_precision_score(y, z.score)) if y.sum() else np.nan,
        "precision": precision, "recall": recall, "f1": f1,
        "ticker_days": len(ev), "positive_ticker_days": int(pos.sum()),
        "detected_positive_ticker_days": detected,
        "event_detection_rate": detected / int(pos.sum()) if pos.sum() else np.nan,
        "false_alarm_ticker_days": false,
        "false_alarm_ticker_day_rate": false / len(ev) if len(ev) else np.nan,
        "alert_rows": n_alert,
        "successful_detected_events_with_lead":len(lead_values),
        "lead_median_minutes":float(np.median(lead_values)) if lead_values else np.nan,
        "lead_p10_minutes":float(np.quantile(lead_values,.1)) if lead_values else np.nan,
        "lead_p90_minutes":float(np.quantile(lead_values,.9)) if lead_values else np.nan,
    }

def choose_threshold(d, scores, target, cap=FAR_CAP):
    z = d[["ticker", "trading_date"]].copy()
    z["score"] = np.asarray(scores, dtype=float)
    z["y"] = np.asarray(target, dtype=np.int8)
    ev = z.groupby(["ticker", "trading_date"], sort=False).agg(
        positive=("y", "max"), max_alert=("score", "max"))
    suc = z[z.y.eq(1)].groupby(["ticker", "trading_date"], sort=False).score.max().rename("max_success")
    ev = ev.join(suc).reset_index()
    ev["max_success"] = ev.max_success.fillna(-np.inf)
    values = np.unique(np.r_[ev.max_alert.to_numpy(), ev.max_success.to_numpy()])
    values = values[np.isfinite(values)]
    candidates = np.r_[values, np.nextafter(values.max(), np.inf)] if len(values) else [1.000001]
    positive = ev.positive.to_numpy(dtype=bool)
    am = ev.max_alert.to_numpy(dtype=float)
    sm = ev.max_success.to_numpy(dtype=float)
    best = None
    for th in candidates:
        alerts = am >= th
        detected = positive & (sm >= th)
        far = float((alerts & ~detected).sum() / len(ev))
        if far <= cap:
            det = float(detected.sum() / max(1, positive.sum()))
            key = (det, -far, float(th))
            if best is None or key > best[0]:
                best = (key, float(th))
    return best[1] if best else float(np.nextafter(max(values), np.inf))

def fit_rf(train, val, feats, target_col=LABEL, depth=10, trees=60, class_weight=None):
    xtr, _ = encode_frame(train, feats)
    xv, _ = encode_frame(val, feats)
    model = RandomForestClassifier(n_estimators=trees, max_depth=depth, min_samples_leaf=20,
        max_features="sqrt", class_weight=class_weight, max_samples=.8,
        n_jobs=2, random_state=SEED)
    model.fit(xtr, train[target_col].astype(np.int8).to_numpy())
    return model.predict_proba(xv)[:, 1].astype(np.float32), model

def fit_lgbm(train, val, feats, target_col):
    from lightgbm import LGBMClassifier
    xtr, _ = encode_frame(train, feats)
    xv, _ = encode_frame(val, feats)
    y = train[target_col].astype(np.int8).to_numpy()
    model = LGBMClassifier(objective="binary", n_estimators=240, learning_rate=.04,
        num_leaves=15, max_depth=7, min_child_samples=50, reg_lambda=2.0,
        class_weight="balanced", n_jobs=4, random_state=SEED, verbosity=-1)
    model.fit(xtr, y)
    return model.predict_proba(xv)[:, 1].astype(np.float32), model

def make_state_scores(train, val, feats):
    # Session x point-in-time cumulative-surge-band LGBM with hierarchical
    # session/global fallback for sparse states.
    score, route = fit_lgbm(train, val, feats, LABEL)[0], np.full(len(val), "pooled_fallback", dtype=object)
    for state in ("premarket", "regular"):
        tr = train[train.premarket_or_regular.eq(state)]
        ix = np.flatnonzero(val.premarket_or_regular.eq(state).to_numpy())
        if len(tr) < STATE_MIN_ROWS or int(tr[LABEL].sum()) < STATE_MIN_POS or not len(ix):
            continue
        p, _ = fit_lgbm(tr, val.iloc[ix], feats, LABEL)
        score[ix] = p
        route[ix] = state
    for session in ("premarket", "regular"):
        for band in ("below_50pct", "50-100%", "100-200%", "200%+"):
            tr = train[train.premarket_or_regular.eq(session) & train.surge_band.eq(band)]
            ix = np.flatnonzero((val.premarket_or_regular.eq(session) & val.surge_band.eq(band)).to_numpy())
            if len(tr) < STATE_MIN_ROWS or int(tr[LABEL].sum()) < STATE_MIN_POS or not len(ix):
                continue
            p, _ = fit_lgbm(tr, val.iloc[ix], feats, LABEL)
            score[ix] = p
            route[ix] = f"{session}|{band}"
    return score, route

def anomaly_scores(train, val, feats):
    xtr, names = encode_frame(train, feats)
    xv, _ = encode_frame(val, feats)
    med = np.nanmedian(xtr, axis=0)
    med[~np.isfinite(med)] = 0
    xtr = np.where(np.isfinite(xtr), xtr, med)
    xv = np.where(np.isfinite(xv), xv, med)
    scaler = StandardScaler()
    xtr_s = scaler.fit_transform(xtr)
    xv_s = scaler.transform(xv)
    rng = np.random.default_rng(SEED)
    take = rng.choice(len(xtr_s), size=min(12000, len(xtr_s)), replace=False)
    iso = IsolationForest(n_estimators=100, max_samples=min(512, len(take)), contamination="auto",
                          n_jobs=2, random_state=SEED)
    iso.fit(xtr_s[take])
    return -iso.score_samples(xtr_s).astype(np.float32), -iso.score_samples(xv_s).astype(np.float32), {
        "anomaly_fit_rows": len(take), "scaler_fit": "outer/inner train only", "isolation_forest_fit": "outer/inner train only"}

def add_horizon_labels(d):
    bar = pd.to_datetime(d.bar_timestamp_et, utc=True, errors="coerce")
    hit = pd.to_datetime(d.main_first_hit_bar_timestamp_et, utc=True, errors="coerce")
    offset = (hit - bar).dt.total_seconds() / 60.0
    for h in (1, 3, 5, 10):
        col = f"label_{h}m"
        d[col] = 0
        has_hit = hit.notna()
        d.loc[has_hit & offset.le(h), col] = 1
    d["hit_offset_minutes"] = offset
    return d

def sample_train_indices(indices, y, maximum=100000):
    if len(indices) <= maximum:
        return indices
    local_y = np.asarray(y, dtype=np.int8)
    pos = np.flatnonzero(local_y == 1)
    neg = np.flatnonzero(local_y == 0)
    pos_budget = min(len(pos), max(10000, int(maximum * .25)))
    neg_budget = maximum - pos_budget
    rng = np.random.default_rng(SEED)
    chosen = np.r_[rng.choice(pos, pos_budget, replace=False) if len(pos) > pos_budget else pos,
                   rng.choice(neg, min(neg_budget, len(neg)), replace=False)]
    return indices[np.sort(chosen)]

_SEQ_CONTEXT = {}

def sequence_arrays(df, target_idx, cols, mean, scale, med, width=12):
    # Fixed clock slots, exact previous completed-minute samples only; missing
    # or irregular minutes are zero-padded and marked by an explicit mask.
    out = np.zeros((len(target_idx), width, len(cols) + 1), dtype=np.float32)
    key = (id(df), tuple(cols))
    if key not in _SEQ_CONTEXT:
        times = pd.to_datetime(df.prediction_time_et, utc=True, errors="coerce")
        tvalues = times.astype("int64").to_numpy()
        tickers = df.ticker.astype(str).to_numpy()
        days = df.trading_date.astype(str).to_numpy()
        valid_time = times.notna().to_numpy()
        lookup = {(tickers[i], days[i], int(tvalues[i])): int(i)
                  for i in np.flatnonzero(valid_time)}
        raw = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        _SEQ_CONTEXT[key] = (lookup, tvalues, tickers, days, raw)
    lookup, tvalues, tickers, days, raw = _SEQ_CONTEXT[key]
    minute_ns = 60_000_000_000
    for out_i, idx in enumerate(target_idx):
        idx = int(idx)
        t = int(tvalues[int(idx)])
        ticker, day = tickers[idx], days[idx]
        for lag in range(width):
            source = lookup.get((ticker, day, t - lag * minute_ns))
            if source is None:
                continue
            x = raw[source]
            x = np.where(np.isfinite(x), x, med)
            out[out_i, width - 1 - lag, :-1] = (x - mean) / scale
            out[out_i, width - 1 - lag, -1] = 1.0
    return out

def fit_cnn(train_df, val_df, all_df, train_idx, val_idx, feature_cols, target_col=LABEL, epochs=5):
    import torch
    from torch import nn
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    raw = train_df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    med = np.nanmedian(raw, axis=0).astype(np.float32)
    med[~np.isfinite(med)] = 0
    filled = np.where(np.isfinite(raw), raw, med)
    mean = filled.mean(axis=0).astype(np.float32)
    scale = filled.std(axis=0).astype(np.float32)
    scale[scale < 1e-6] = 1
    xtr = sequence_arrays(all_df, train_idx, feature_cols, mean, scale, med)
    xva = sequence_arrays(all_df, val_idx, feature_cols, mean, scale, med)
    ytr = train_df.loc[train_idx, target_col].to_numpy(dtype=np.float32)
    yva = val_df.loc[val_idx, target_col].to_numpy(dtype=np.float32)
    chosen = sample_train_indices(np.arange(len(ytr)), ytr, 100000)
    xtr, ytr = xtr[chosen], ytr[chosen]
    class PositionalCNN(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(channels, 24, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv1d(24, 16, kernel_size=3, padding=1), nn.ReLU(),
                nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Dropout(.2), nn.Linear(16, 1))
        def forward(self, x):
            return self.net(x.transpose(1, 2)).squeeze(1)
    model = PositionalCNN(xtr.shape[2])
    positives = max(1, int(ytr.sum()))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(ytr)-positives)/positives], dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    tensor = torch.tensor(xtr, dtype=torch.float32)
    labels = torch.tensor(ytr, dtype=torch.float32)
    rng = np.random.default_rng(SEED)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(labels))
        for start in range(0, len(order), 1024):
            ix = order[start:start+1024]
            opt.zero_grad()
            loss = criterion(model(tensor[ix]), labels[ix])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(xva, dtype=torch.float32))).cpu().numpy()
    return p.astype(np.float32), {"epochs": epochs, "train_sample_rows": len(ytr),
        "sequence_width": 12, "sequence_channels": feature_cols + ["observed_minute_mask"],
        "normalization_fit": "train only; median imputation and z-score"}

def write_checkpoint(method, fold, outer, inner, threshold, detail):
    dest = OUT / method
    dest.mkdir(parents=True, exist_ok=True)
    outer_path, inner_path = dest / f"outer_{fold}.csv.gz", dest / f"inner_{fold}.csv.gz"
    outer.to_csv(outer_path, index=False, compression="gzip")
    inner.to_csv(inner_path, index=False, compression="gzip")
    meta = {"method": method, "fold": fold, "threshold_from_inner_validation": float(threshold),
            "false_alarm_cap": FAR_CAP, "detail": detail,
            "outer_rows": len(outer), "inner_rows": len(inner),
            "outer_period_start": str(outer.trading_date.min()), "outer_period_end": str(outer.trading_date.max())}
    (dest / f"checkpoint_{fold}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def fit_method(method, fold, fit_days, eval_days, df, feature_set):
    fit = df[df.trading_date.isin(fit_days)].copy()
    outer = df[df.trading_date.isin(eval_days) & df.proactive_early_warning_eligible.eq(1)].copy()
    fit = fit[fit[LABEL].isin([0,1])].copy()
    outer = outer.sort_values(["ticker", "trading_date", "prediction_time_et"]).reset_index(drop=True)
    dates = sorted(fit.trading_date.unique())
    cut = max(1, int(len(dates) * .80))
    inner_fit_days, inner_val_days = dates[:cut], dates[cut:]
    inner_fit = fit[fit.trading_date.isin(inner_fit_days)].copy()
    inner = fit[fit.trading_date.isin(inner_val_days) & fit.proactive_early_warning_eligible.eq(1)].copy()
    inner = inner.sort_values(["ticker", "trading_date", "prediction_time_et"]).reset_index(drop=True)
    detail = {"inner_train_dates": len(inner_fit_days), "inner_validation_dates": len(inner_val_days),
              "inner_train_rows": len(inner_fit), "inner_proactive_rows": len(inner),
              "outer_train_rows": len(fit), "outer_proactive_rows": len(outer)}
    target = LABEL
    feats = BASE
    if method == "energy":
        feats = ALL + ENERGY
        # Derived fields were computed before fold filtering and are causal.
    elif method == "state":
        feats = BASE
    elif method == "horizon":
        feats = BASE
        # Handled per horizon in run() wrapper.
    elif method == "anomaly":
        feats = ALL
    elif method == "cnn":
        feats = ["return_1m", "return_acceleration_1m", "volume_change_1m",
                 "relative_volume_5m", "range_expansion_3m", "bar_vwap_deviation",
                 "current_drawdown_from_running_high"]
    else:
        raise ValueError(method)
    if method == "state":
        inner_score, inner_route = make_state_scores(inner_fit, inner, feats)
        threshold = choose_threshold(inner, inner_score, inner[LABEL].to_numpy(dtype=np.int8))
        outer_score, outer_route = make_state_scores(fit, outer, feats)
        detail["inner_routes"] = pd.Series(inner_route).value_counts().to_dict()
        detail["outer_routes"] = pd.Series(outer_route).value_counts().to_dict()
    elif method == "anomaly":
        ia_tr, ia_val, _ = anomaly_scores(inner_fit, inner, feats)
        xit, _ = encode_frame(inner_fit, feats); xiv, _ = encode_frame(inner, feats)
        xit = np.column_stack([xit, ia_tr]); xiv = np.column_stack([xiv, ia_val])
        imodel = RandomForestClassifier(n_estimators=50, max_depth=10, min_samples_leaf=20,
            max_features="sqrt", max_samples=.8, n_jobs=2, random_state=SEED)
        imodel.fit(xit, inner_fit[LABEL].astype(np.int8))
        inner_score = imodel.predict_proba(xiv)[:,1]
        threshold = choose_threshold(inner, inner_score, inner[LABEL].to_numpy(dtype=np.int8))
        oa_tr, oa_val, det = anomaly_scores(fit, outer, feats)
        xot, _ = encode_frame(fit, feats); xov, _ = encode_frame(outer, feats)
        omodel = RandomForestClassifier(n_estimators=50, max_depth=10, min_samples_leaf=20,
            max_features="sqrt", max_samples=.8, n_jobs=2, random_state=SEED)
        omodel.fit(np.column_stack([xot, oa_tr]), fit[LABEL].astype(np.int8))
        outer_score = omodel.predict_proba(np.column_stack([xov, oa_val]))[:,1]
        detail.update(det)
    elif method == "cnn":
        # indices are global row indexes; preserve aligned ordering.
        inner_fit_idx = inner_fit.index.to_numpy()
        inner_idx = inner.index.to_numpy()
        inner_score, cnn_detail = fit_cnn(inner_fit, inner, df, inner_fit_idx, inner_idx, feats)
        threshold = choose_threshold(inner, inner_score, inner[LABEL].to_numpy(dtype=np.int8))
        fit_idx = fit.index.to_numpy(); outer_idx = outer.index.to_numpy()
        outer_score, outer_cnn_detail = fit_cnn(fit, outer, df, fit_idx, outer_idx, feats)
        detail.update({"inner_cnn": cnn_detail, "outer_cnn": outer_cnn_detail})
    else:
        inner_score, _ = fit_rf(inner_fit, inner, feats, depth=10, trees=50)
        threshold = choose_threshold(inner, inner_score, inner[LABEL].to_numpy(dtype=np.int8))
        outer_score, _ = fit_rf(fit, outer, feats, depth=10, trees=50)
    inner_out = inner[["ticker","trading_date","prediction_time_et","main_first_hit_bar_timestamp_et",LABEL]].rename(columns={LABEL:"y"}).copy()
    inner_out["score"] = inner_score
    outer_out = outer[["ticker","trading_date","prediction_time_et","main_first_hit_bar_timestamp_et",LABEL]].rename(columns={LABEL:"y"}).copy()
    outer_out["score"] = outer_score
    outer_out["threshold"] = threshold
    outer_out["method"] = method
    if method == "horizon":
        raise RuntimeError("Horizon uses dedicated multi-target routine")
    write_checkpoint(method, fold, outer_out, inner_out, threshold, detail)

def fit_horizons(fold, fit_days, eval_days, df):
    fit = df[df.trading_date.isin(fit_days)].copy()
    outer = df[df.trading_date.isin(eval_days) & df.proactive_early_warning_eligible.eq(1)].copy()
    dates = sorted(fit.trading_date.unique()); cut = max(1, int(len(dates)*.8))
    inner_fit = fit[fit.trading_date.isin(dates[:cut])].copy()
    inner = fit[fit.trading_date.isin(dates[cut:]) & fit.proactive_early_warning_eligible.eq(1)].copy()
    inner = inner.sort_values(["ticker","trading_date","prediction_time_et"]).reset_index(drop=True)
    outer = outer.sort_values(["ticker","trading_date","prediction_time_et"]).reset_index(drop=True)
    detail = {}
    for h in (1,3,5,10):
        target = f"label_{h}m"
        inner_score, _ = fit_lgbm(inner_fit, inner, BASE, target)
        th = choose_threshold(inner, inner_score, inner[target].to_numpy(dtype=np.int8))
        outer_score, _ = fit_lgbm(fit, outer, BASE, target)
        inner_o = inner[["ticker","trading_date","prediction_time_et","main_first_hit_bar_timestamp_et",target]].rename(columns={target:"y"}).copy()
        inner_o["score"] = inner_score
        outer_o = outer[["ticker","trading_date","prediction_time_et","main_first_hit_bar_timestamp_et",target]].rename(columns={target:"y"}).copy()
        outer_o["score"] = outer_score; outer_o["threshold"] = th; outer_o["method"] = f"horizon_{h}m"
        write_checkpoint(f"horizon_{h}m", fold, outer_o, inner_o, th, {"horizon_minutes":h,
            "inner_train_rows":len(inner_fit),"inner_eval_rows":len(inner),"outer_train_rows":len(fit),
            "outer_eval_rows":len(outer),"threshold_tuned_on_inner_dates_only":True})
        detail[f"{h}m"] = {"inner_positive":int(inner[target].sum()),"outer_positive":int(outer[target].sum()),"threshold":th}
    return detail

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="energy,state,horizon,anomaly,cnn")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((fb.OUT/"feature_manifest.json").read_text(encoding="utf-8"))
    usecols = list(dict.fromkeys(BASE+ALL+META+["bar_timestamp_et"]))
    df = pd.read_csv(DATA,usecols=usecols,low_memory=False)
    df = df[df.dataset_split.isin(["train","validation"])].copy()
    df[LABEL] = pd.to_numeric(df[LABEL],errors="coerce")
    df = df[df[LABEL].isin([0,1])].copy()
    df["proactive_early_warning_eligible"] = pd.to_numeric(df.proactive_early_warning_eligible,errors="coerce").fillna(0).astype(int)
    df["current_drawdown_from_running_high"] = pd.to_numeric(df.current_drawdown_from_running_high,errors="coerce")
    df = add_energy_features(df)
    df = add_horizon_labels(df)
    df.reset_index(drop=True, inplace=True)
    # Ensure labels for shorter horizons are derived only from known 10m outcomes.
    # The input consists exclusively of resolved main-label rows.
    selected = [m.strip() for m in args.methods.split(",") if m.strip()]
    valid_methods = {"energy","state","horizon","anomaly","cnn"}
    if set(selected)-valid_methods: raise ValueError(f"Unknown methods: {set(selected)-valid_methods}")
    status=[]
    for method in selected:
        for fold, fit_days, eval_days in get_folds():
            checkpoints = (OUT / (f"horizon_1m/checkpoint_{fold}.json") if method=="horizon"
                          else OUT/method/f"checkpoint_{fold}.json")
            if args.resume and method=="horizon":
                done=all((OUT/f"horizon_{h}m"/f"checkpoint_{fold}.json").is_file() for h in (1,3,5,10))
            else: done=checkpoints.is_file()
            if done:
                print(f"skip cached {method}/{fold}",flush=True); continue
            print(f"start {method}/{fold}",flush=True); started=time.time()
            if method=="horizon":
                detail=fit_horizons(fold,fit_days,eval_days,df)
            else:
                fit_method(method,fold,fit_days,eval_days,df,ALL)
                detail={}
            row={"method":method,"fold":fold,"elapsed_seconds":time.time()-started,"status":"complete","detail":detail}
            status.append(row)
            (OUT/"progress.json").write_text(json.dumps({"completed_this_run":status,"last_completed":row},indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    # Baseline checkpoint is a read-only reuse of earlier rolling outer scores.
    base = pd.read_csv(BASE_SCORES)
    base = base[(base.model=="18_features_depth10") & base.fold.isin([x[0] for x in get_folds()])].copy()
    base["threshold"] = .27570; base["method"]="baseline_18rf"
    base["main_first_hit_bar_timestamp_et"] = base.hit_time
    base["y"] = base.y.astype(np.int8)
    base.to_csv(OUT/"baseline_18rf_outer_scores.csv.gz",index=False,compression="gzip")
    # Reconcile outer-fold predictions and report period metrics at thresholds
    # fixed before each outer validation period.
    metric_rows=[]
    files=[OUT/"baseline_18rf_outer_scores.csv.gz"]
    files += list(OUT.glob("*/outer_*.csv.gz"))
    for path in files:
        d=pd.read_csv(path)
        if not {"ticker","trading_date","y","score","threshold","method"}.issubset(d.columns): continue
        fold_match=path.name.replace("outer_","").replace(".csv.gz","") if path.name.startswith("outer_") else None
        if fold_match: d["fold"]=fold_match
        if "fold" not in d: continue
        m=metric_for_threshold(d,d.score,d.y,d.threshold.iloc[0])
        metric_rows.append({"fold":d.fold.iloc[0],"method":d.method.iloc[0],"threshold":float(d.threshold.iloc[0]),**m})
    if metric_rows:
        pd.DataFrame(metric_rows).to_csv(OUT/"outer_period_metrics.csv",index=False)
    audit={"outer_folds":[{"fold":n,"train_start":min(t),"train_end":max(t),"validation_start":min(v),"validation_end":max(v),"n_train_dates":len(t),"n_validation_dates":len(v)} for n,t,v in get_folds()],
           "test_rows_used":0,"test_scored":False,"external_api_requests":0,
           "baseline":"18-feature RF, max_depth=10, threshold from the local baseline experiment, reuses saved outer-fold score predictions",
           "new_method_threshold":"inner chronological holdout at end of outer training period; never outer validation",
           "energy_features":ENERGY,"state_definition":"hierarchical premarket/regular then session x point-in-time surge_band models; fit only if >=5,000 rows and >=100 positives, otherwise fallback",
           "horizon_targets":"derived from resolved 10m main label and first-hit offset; labels 1/3/5/10m; no unresolved outcomes coded negative",
           "cnn_sequence":"12 completed prediction-time slots; exact minute joins only; gaps zero padded with observed mask; train-only median and z-score",
           "anomaly":"IsolationForest fit only to each inner/outer train set with train-only imputation/scaling",
           "data_rows_train_validation_only":len(df),"split_group_leakage_check":"to be written after aggregate",
           "resume_checkpoints":"one outer+inner score file and JSON metadata per method/fold; existing files skipped with --resume"}
    (OUT/"experiment_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    print(f"checkpointed experiment artifacts under {OUT}",flush=True)

if __name__=="__main__":
    main()
