"""Train-discovered precursor-pattern analysis with chronological validation only.

The existing test split is intentionally never loaded into the analysis frame.
All lagged features use exact prior completed minute rows within ticker-day.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler
from matplotlib import font_manager

import run_proactive_methods_comparison as runner
from train_proactive_early_warning_models import encode_frame

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/modeling/early_warning_enhanced_20241007_20261002_v1/enhanced_main_samples.csv.gz"
OUT = ROOT / "outputs/experiments/precrash_patterns_20261011_v1"
LABEL = runner.LABEL
KEY = ["ticker", "trading_date"]
BASE = runner.BASE
RAW_DIR = ROOT / "data/raw/massive/flat_files/us_stocks_sip/minute_aggs_v1"
FONT_PATH = Path("C:/Windows/Fonts/malgun.ttf")
if FONT_PATH.is_file():
    font_manager.fontManager.addfont(str(FONT_PATH))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
plt.rcParams["axes.unicode_minus"] = False

PATTERN_FEATURES = []
SOURCES = {
    "ret1": "return_1m", "ret3": "return_3m", "ret5": "return_5m",
    "relvol": "relative_volume_5m", "turnover": "trading_value_ratio_5m",
    "rsi": "rsi", "vwap": "bar_vwap_deviation", "volatility": "volatility_5m",
    "failed_high": "failed_high_update_count_5m", "new_high": "new_high_count_5m",
}
LAGS = (5, 10, 20)
_GROUP_INDEX: dict[tuple[str,str], tuple[np.ndarray,np.ndarray]] = {}
_CONTROL_POOLS: dict[str, dict[tuple, pd.DataFrame]] = {}


def load_data() -> pd.DataFrame:
    manifest = json.loads((ROOT / "outputs/experiments/realtime_running_high_dataset_20261010/feature_manifest.json").read_text(encoding="utf-8"))
    needed = list(dict.fromkeys(manifest["features"] + runner.ALL + runner.META + ["bar_timestamp_et"]))
    needed_set=set(needed)
    d = pd.read_csv(DATA, usecols=lambda c: c in needed_set, low_memory=False)
    # Deliberately discard test rows immediately, before any statistical or feature operation.
    d = d[d.dataset_split.isin(["train", "validation"])].copy()
    d[LABEL] = pd.to_numeric(d[LABEL], errors="coerce")
    d = d[d[LABEL].isin([0, 1])].copy()
    d["current_drawdown_from_running_high"] = pd.to_numeric(d.current_drawdown_from_running_high, errors="coerce")
    d["proactive_early_warning_eligible"] = pd.to_numeric(d.proactive_early_warning_eligible, errors="coerce").fillna(0).astype(int)
    d["prediction_utc"] = pd.to_datetime(d.prediction_time_et, utc=True, errors="coerce")
    d["hit_utc"] = pd.to_datetime(d.main_first_hit_bar_timestamp_et, utc=True, errors="coerce")
    d["elapsed_minutes_since_0400"] = pd.to_numeric(d.elapsed_minutes_since_0400, errors="coerce")
    d.sort_values(KEY + ["prediction_utc"], inplace=True, kind="mergesort")
    d.reset_index(drop=True,inplace=True)
    for k,ix in d.groupby(KEY,sort=False).indices.items():
        idx=np.asarray(ix,dtype=np.int64)
        times=d.loc[idx,"prediction_utc"].array.asi8
        _GROUP_INDEX[(str(k[0]),str(k[1]))]=(idx,times)
    # Cache matched-control candidate pools once per split; reuse for 5/10/20m analyses.
    crash_idx=pd.MultiIndex.from_frame(d.loc[d[LABEL].eq(1),KEY].astype(str)).unique()
    for split in ("train","validation"):
        ds=d[d.dataset_split.eq(split)]
        ds_keys=pd.MultiIndex.from_frame(ds[KEY].astype(str))
        local_crash=crash_idx.intersection(ds_keys.unique())
        local=~ds_keys.isin(local_crash) & ds[LABEL].eq(0).to_numpy()
        clean=ds.loc[local].copy()
        clean["elapsed_bin"]=(clean.elapsed_minutes_since_0400//15).astype("Int64")
        clean["dd_bin"]=pd.cut(clean.current_drawdown_from_running_high,[-np.inf,.05,.10,np.inf],labels=["0-5","5-10","10+"]).astype(str)
        clean["quarter"]=clean.trading_date.str.slice(0,7)
        _CONTROL_POOLS[split]={k:v for k,v in clean.groupby(["quarter","premarket_or_regular","surge_band","elapsed_bin","dd_bin"],dropna=False,sort=False)}
    grouped = d.groupby(KEY, sort=False, observed=True)
    for name, col in SOURCES.items():
        cur = pd.to_numeric(d[col], errors="coerce")
        for lag in LAGS:
            prev = grouped[col].shift(lag)
            prev_time = grouped.prediction_utc.shift(lag)
            exact = (d.prediction_utc - prev_time).dt.total_seconds().div(60).eq(lag)
            prev = pd.to_numeric(prev, errors="coerce").where(exact)
            if name in ("relvol", "turnover", "volatility"):
                x = np.log1p(cur.clip(lower=0)) - np.log1p(prev.clip(lower=0))
            else:
                x = cur - prev
            colname = f"pattern_{name}_delta_{lag}m"
            d[colname] = x.replace([np.inf, -np.inf], np.nan)
            PATTERN_FEATURES.append(colname)
    # Directional price/activity divergences and high-rejection persistence.
    for lag in LAGS:
        rd, vd = d[f"pattern_ret5_delta_{lag}m"], d[f"pattern_relvol_delta_{lag}m"]
        d[f"pattern_price_volume_divergence_{lag}m"] = rd - vd
        d[f"pattern_failed_high_per_volume_{lag}m"] = (
            d[f"pattern_failed_high_delta_{lag}m"] / (1.0 + pd.to_numeric(d.relative_volume_5m, errors="coerce").clip(lower=0))
        )
        PATTERN_FEATURES.extend([f"pattern_price_volume_divergence_{lag}m", f"pattern_failed_high_per_volume_{lag}m"])
    d.reset_index(drop=True, inplace=True)
    return d


def compute_metrics(d: pd.DataFrame, score: np.ndarray, threshold: float, name: str, fold: str) -> dict:
    out = d[["ticker", "trading_date", "prediction_time_et", "main_first_hit_bar_timestamp_et", LABEL]].copy()
    out.rename(columns={LABEL: "y"}, inplace=True)
    m = runner.metric_for_threshold(out, score, out.y.to_numpy(dtype=np.int8), threshold)
    m.update({"method": name, "fold": fold, "threshold": float(threshold), "proactive_drawdown_lt10": True})
    return m


def rf_scores(fit: pd.DataFrame, ev: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, RandomForestClassifier]:
    # Deterministic train-only cap preserves all positives and samples negatives
    # to bound runtime/memory; validation and outer rows are never downsampled.
    take=runner.sample_train_indices(np.arange(len(fit)),fit[LABEL].astype(np.int8).to_numpy(),maximum=100000)
    sampled=fit.iloc[take]
    xfit, _ = encode_frame(sampled, features)
    xev, _ = encode_frame(ev, features)
    model = RandomForestClassifier(n_estimators=40, max_depth=10, min_samples_leaf=20,
        max_features="sqrt", class_weight=None, max_samples=.8, n_jobs=1, random_state=41)
    model.fit(xfit, sampled[LABEL].astype(np.int8).to_numpy())
    return model.predict_proba(xev)[:, 1].astype(np.float32), model


def rolling_model_eval(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_rows, importance_rows = [], []
    for fold, fit_days, eval_days in runner.get_folds():
        saved_metrics=OUT/f"checkpoint_model_fair_{fold}.json"
        saved_importance=OUT/f"importance_{fold}.csv"
        if saved_metrics.is_file() and all((OUT/f"scores_{m}_{fold}.csv.gz").is_file() for m in ("rf18_nested","rf18_plus_precursor")):
            score_rows.extend(json.loads(saved_metrics.read_text(encoding="utf-8")))
            if saved_importance.is_file(): importance_rows.extend(pd.read_csv(saved_importance).to_dict("records"))
            print(f"resume cached model fold {fold}",flush=True)
            continue
        fit = d[d.trading_date.isin(fit_days)].copy()
        outer = d[d.trading_date.isin(eval_days) & d.proactive_early_warning_eligible.eq(1)].copy()
        fit = fit[fit[LABEL].isin([0, 1])]
        fit_dates = sorted(fit.trading_date.unique())
        cut = max(1, int(len(fit_dates) * .8))
        inner_fit = fit[fit.trading_date.isin(fit_dates[:cut])]
        inner = fit[fit.trading_date.isin(fit_dates[cut:]) & fit.proactive_early_warning_eligible.eq(1)].copy()
        inner.sort_values(["ticker", "trading_date", "prediction_time_et"], inplace=True)
        outer.sort_values(["ticker", "trading_date", "prediction_time_et"], inplace=True)
        # Fair comparison: identical dates, estimator, risk-set, and nested threshold protocol.
        fold_rows=[]; fold_imp=[]
        for method, features in [("rf18_nested", BASE), ("rf18_plus_precursor", BASE + PATTERN_FEATURES)]:
            print(f"fit {method}/{fold}: {len(inner_fit):,} train rows, {len(inner):,} calibration rows, {len(outer):,} validation rows",flush=True)
            p_inner, _ = rf_scores(inner_fit, inner, features)
            threshold = runner.choose_threshold(inner, p_inner, inner[LABEL].to_numpy(dtype=np.int8), cap=.025)
            p_outer, model = rf_scores(fit, outer, features)
            row = compute_metrics(outer, p_outer, threshold, method, fold)
            row["outer_period_start"] = str(outer.trading_date.min())
            row["outer_period_end"] = str(outer.trading_date.max())
            row["inner_fit_dates"] = len(fit_dates[:cut])
            row["inner_calibration_dates"] = len(fit_dates[cut:])
            score_rows.append(row); fold_rows.append(row)
            if method == "rf18_plus_precursor":
                for feat, imp in zip(features, model.feature_importances_):
                    rec={"fold": fold, "feature": feat, "importance": float(imp), "feature_group": "pattern" if feat in PATTERN_FEATURES else "baseline"}
                    importance_rows.append(rec); fold_imp.append(rec)
            saved = outer[["ticker", "trading_date", "prediction_time_et", "main_first_hit_bar_timestamp_et", LABEL, "current_drawdown_from_running_high"]].copy()
            saved["score"] = p_outer; saved["threshold"] = threshold; saved["method"] = method; saved["fold"] = fold
            saved.to_csv(OUT / f"scores_{method}_{fold}.csv.gz", index=False, compression="gzip")
        # Reuse the previously saved baseline forecasts, restricted to the exact
        # proactive risk set. No old model is retrained or modified here.
        baseline_path = ROOT / "outputs/experiments/proactive_methods_comparison_v1/baseline_18rf_outer_scores.csv.gz"
        base = pd.read_csv(baseline_path)
        base = base[base.fold.eq(fold)].copy()
        elig = outer[["ticker","trading_date","prediction_time_et","current_drawdown_from_running_high"]]
        base = base.merge(elig, on=["ticker","trading_date","prediction_time_et"], how="inner", validate="one_to_one")
        if not base.empty:
            if "hit_time" in base.columns: base.drop(columns=["hit_time"],inplace=True)
            base.rename(columns={"y":LABEL},inplace=True)
            row=compute_metrics(base,base.score.to_numpy(dtype=float),.27570,"rf18_existing_fixed",fold)
            row["outer_period_start"]=str(base.trading_date.min()); row["outer_period_end"]=str(base.trading_date.max())
            row["inner_fit_dates"]=np.nan; row["inner_calibration_dates"]=np.nan
            score_rows.append(row); fold_rows.append(row)
        saved_importance.write_text(pd.DataFrame(fold_imp).to_csv(index=False),encoding="utf-8")
        saved_metrics.write_text(json.dumps(fold_rows,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    res = pd.DataFrame(score_rows)
    res.to_csv(OUT / "rolling_validation_metrics.csv", index=False)
    imp = pd.DataFrame(importance_rows)
    if not imp.empty: imp.to_csv(OUT / "pattern_model_feature_importance.csv", index=False)
    return res, imp


def event_anchors(d: pd.DataFrame, lead: int) -> pd.DataFrame:
    pos = d[(d[LABEL].eq(1)) & d.hit_utc.notna()]
    events = pos.groupby(KEY + ["main_first_hit_bar_timestamp_et"], sort=False).agg(
        hit_utc=("hit_utc", "first"), dataset_split=("dataset_split", "first")).reset_index()
    anchors=[]
    for e in events.itertuples(index=False):
        target = e.hit_utc - pd.Timedelta(minutes=lead)
        group=_GROUP_INDEX.get((str(e.ticker),str(e.trading_date)))
        if group is None: continue
        indices,times=group; j=int(np.searchsorted(times,target.value))
        if j>=len(times) or times[j]!=target.value: continue
        ix=int(indices[j])
        r=d.loc[ix]
        anchors.append({"ticker":e.ticker,"trading_date":e.trading_date,"dataset_split":e.dataset_split,
            "hit_time":e.main_first_hit_bar_timestamp_et,"anchor_time":r.prediction_time_et,"anchor_utc":r.prediction_utc,
            "lead_minutes":lead,"current_drawdown":r.current_drawdown_from_running_high,
            "premarket_or_regular":r.premarket_or_regular,"surge_band":r.surge_band,
            "elapsed":r.elapsed_minutes_since_0400,"source_index":ix})
    return pd.DataFrame(anchors)


def build_matched_controls(d: pd.DataFrame, cases: pd.DataFrame, lead: int, seed: int=101) -> pd.DataFrame:
    # Controls come only from ticker-days with no observed positive main-label row.
    split=str(d.dataset_split.iloc[0]) if len(d) else ""
    pool_groups=_CONTROL_POOLS.get(split,{})
    cs=cases.copy()
    if cs.empty: return cs
    cs["elapsed_bin"]=(cs.elapsed // 15).astype("Int64")
    cs["dd_bin"]=pd.cut(cs.current_drawdown,[-np.inf,.05,.10,np.inf],labels=["0-5","5-10","10+"]).astype(str)
    cs["quarter"]=cs.trading_date.str.slice(0,7)
    rng=np.random.default_rng(seed); rows=[]; used=set()
    for case in cs.itertuples(index=False):
        key=(case.quarter,case.premarket_or_regular,case.surge_band,case.elapsed_bin,case.dd_bin)
        candidates=pool_groups.get(key)
        if candidates is None or candidates.empty: continue
        # nearest observation clock time and drawdown, with no outcome-derived matching variables.
        score=(candidates.elapsed_minutes_since_0400.astype(float)-float(case.elapsed)) .abs().to_numpy()
        dd=(candidates.current_drawdown_from_running_high.astype(float)-float(case.current_drawdown)).abs().to_numpy()
        ix=np.lexsort((rng.random(len(candidates)),dd,score))
        chosen=None
        for j in ix[:min(20,len(ix))]:
            rr=candidates.iloc[int(j)]
            k=(str(rr.ticker),str(rr.trading_date),str(rr.prediction_time_et))
            if k not in used: chosen=rr; used.add(k); break
        if chosen is None: continue
        rows.append({"ticker":chosen.ticker,"trading_date":chosen.trading_date,"dataset_split":chosen.dataset_split,
            "hit_time":"","anchor_time":chosen.prediction_time_et,"anchor_utc":chosen.prediction_utc,"lead_minutes":lead,
            "current_drawdown":chosen.current_drawdown_from_running_high,"premarket_or_regular":chosen.premarket_or_regular,
            "surge_band":chosen.surge_band,"elapsed":chosen.elapsed_minutes_since_0400,"source_index":chosen.name,
            "matched_case_ticker":case.ticker,"matched_case_date":case.trading_date,
            "matched_case_hit_time":case.hit_time})
    return pd.DataFrame(rows)


ANALYSIS_FEATURES = ["return_1m","return_3m","return_5m","return_10m","relative_volume_5m",
    "trading_value_ratio_5m","rsi","bar_vwap_deviation","volatility_5m","volatility_10m",
    "failed_high_update_count_5m","new_high_count_5m","down_close_fraction_5m","current_drawdown_from_running_high"]


def anchor_change_rows(d: pd.DataFrame, anchors: pd.DataFrame, lead: int) -> pd.DataFrame:
    if anchors.empty:return pd.DataFrame()
    ids=anchors.source_index.astype(int).to_numpy(); current=d.loc[ids]
    out=current[["ticker","trading_date","dataset_split","current_drawdown_from_running_high","premarket_or_regular","surge_band","elapsed_minutes_since_0400"]].copy()
    out.rename(columns={"current_drawdown_from_running_high":"current_drawdown","premarket_or_regular":"session","elapsed_minutes_since_0400":"elapsed"},inplace=True)
    out["case"]=anchors.hit_time.astype(str).to_numpy()!=""; out["lead_minutes"]=lead
    pair_t=anchors["matched_case_ticker"].astype(str) if "matched_case_ticker" in anchors else anchors.ticker.astype(str)
    pair_d=anchors["matched_case_date"].astype(str) if "matched_case_date" in anchors else anchors.trading_date.astype(str)
    pair_h=anchors["matched_case_hit_time"].astype(str) if "matched_case_hit_time" in anchors else anchors.hit_time.astype(str)
    out["match_pair_id"]=(pair_t+"|"+pair_d+"|"+pair_h+f"|{lead}").to_numpy()
    for h in (5,10,20):
        lag=ids-h; valid=lag>=0
        safe=np.maximum(lag,0)
        valid &= (d.loc[safe,KEY[0]].to_numpy()==current.ticker.to_numpy()) & (d.loc[safe,KEY[1]].to_numpy()==current.trading_date.to_numpy())
        cur_ns=current.prediction_utc.array.asi8
        prev_ns=d.loc[safe,"prediction_utc"].array.asi8
        dt=(cur_ns-prev_ns)/60_000_000_000
        valid &= np.isclose(dt,h)
        for f in ANALYSIS_FEATURES:
            v0=pd.to_numeric(d.loc[safe,f],errors="coerce").to_numpy(dtype=float).copy()
            v1=pd.to_numeric(current[f],errors="coerce").to_numpy(dtype=float).copy()
            v1[~valid]=np.nan; v0[~valid]=np.nan
            delta=v1-v0; delta[~(np.isfinite(v0)&np.isfinite(v1))]=np.nan
            out[f"{f}_delta_{h}m"]=delta
    out.reset_index(drop=True,inplace=True)
    return out


def paired_analysis(d: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    samples=[]; matchrows=[]
    for lead in (5,10,20):
        cases=event_anchors(d,lead)
        # Discover differences on train; apply the same fixed matching design to validation.
        for split in ("train","validation"):
            for segment, c in [("drawdown_lt10",cases[cases.current_drawdown.lt(.10)]),
                               ("drawdown_ge10",cases[cases.current_drawdown.ge(.10)])]:
                c=c[c.dataset_split.eq(split)].copy()
                controls=build_matched_controls(d[d.dataset_split.eq(split)],c,lead,seed=100+lead+(0 if split=="train" else 1000))
                case_available=len(c)
                if len(controls):
                    matched=set(zip(controls.matched_case_ticker.astype(str),controls.matched_case_date.astype(str),controls.matched_case_hit_time.astype(str)))
                    c=c[c.apply(lambda r:(str(r.ticker),str(r.trading_date),str(r.hit_time)) in matched,axis=1)].copy()
                c["hit_time"]=c.hit_time.astype(str); c["case"]=True
                c["matched_case_ticker"]=c.ticker.astype(str); c["matched_case_date"]=c.trading_date.astype(str); c["matched_case_hit_time"]=c.hit_time.astype(str)
                controls["case"]=False
                an=pd.concat([c,controls],ignore_index=True)
                if not an.empty:
                    q=anchor_change_rows(d,an,lead); q["segment"]=segment; samples.append(q)
                    matchrows.append({"dataset_split":split,"lead_minutes":lead,"segment":segment,"case_anchors_available":case_available,
                                      "matched_case_anchors":len(c),"matched_controls":len(controls),
                                      "match_rate":len(c)/case_available if case_available else np.nan})
    all_s=pd.concat(samples,ignore_index=True) if samples else pd.DataFrame()
    all_s.to_csv(OUT/"matched_precursor_samples.csv.gz",index=False,compression="gzip")
    pd.DataFrame(matchrows).to_csv(OUT/"matched_sample_counts.csv",index=False)
    stat=[]
    for (split,lead,seg),g in all_s.groupby(["dataset_split","lead_minutes","segment"]):
        for col in [c for c in g if "_delta_" in c]:
            case_s=g[g.case].set_index("match_pair_id")[col].pipe(pd.to_numeric,errors="coerce")
            ctrl_s=g[~g.case].set_index("match_pair_id")[col].pipe(pd.to_numeric,errors="coerce")
            pairs=pd.concat([case_s.rename("case"),ctrl_s.rename("control")],axis=1).dropna()
            if len(pairs)<5: continue
            a=pairs.case; b=pairs.control; diff=a-b
            effect=diff.mean()/diff.std(ddof=1) if diff.std(ddof=1)>0 else 0.
            p=float(wilcoxon(diff,alternative="two-sided").pvalue) if np.any(np.abs(diff.to_numpy())>1e-12) else 1.0
            stat.append({"dataset_split":split,"lead_minutes":lead,"segment":seg,"feature":col,"paired_n":len(pairs),"case_n":len(a),"control_n":len(b),
                "case_mean":a.mean(),"control_mean":b.mean(),"case_median":a.median(),"control_median":b.median(),
                "case_q25":a.quantile(.25),"case_q75":a.quantile(.75),"control_q25":b.quantile(.25),"control_q75":b.quantile(.75),
                "mean_difference":diff.mean(),"standardized_effect":effect,"paired_wilcoxon_p":p,
                "case_positive_fraction":float((a>0).mean()),"control_positive_fraction":float((b>0).mean())})
    stats=pd.DataFrame(stat)
    if len(stats):
        stats["p_bh"] = np.nan
        for (split,lead,seg),ix in stats.groupby(["dataset_split","lead_minutes","segment"]).groups.items():
            p=stats.loc[ix,"paired_wilcoxon_p"].to_numpy(); order=np.argsort(p); ranked=p[order]*len(p)/(np.arange(len(p))+1)
            ranked=np.minimum.accumulate(ranked[::-1])[::-1].clip(0,1); back=np.empty_like(ranked); back[order]=ranked
            stats.loc[ix,"p_bh"]=back
        stats.to_csv(OUT/"precursor_group_comparison.csv",index=False)
    return all_s,stats,pd.DataFrame(matchrows)


def sequence_matrix(d: pd.DataFrame, anchors: pd.DataFrame, channels: list[str]) -> tuple[np.ndarray,pd.DataFrame]:
    rows=[]; meta=[]
    for a in anchors.itertuples(index=False):
        ix=int(a.source_index); group=_GROUP_INDEX.get((str(a.ticker),str(a.trading_date)))
        if group is None: continue
        group_ids,times=group; pos=int(np.searchsorted(group_ids,ix))
        if pos<19: continue
        ids=group_ids[pos-19:pos+1]
        if len(ids)!=20 or not np.array_equal(np.diff(times[pos-19:pos+1]),np.full(19,60_000_000_000,dtype=np.int64)): continue
        mat=d.loc[ids,channels].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float)
        if np.isnan(mat).any() or not np.isfinite(mat).all(): continue
        rows.append(mat.T.reshape(-1)); meta.append({"ticker":a.ticker,"trading_date":a.trading_date,
            "dataset_split":a.dataset_split,"hit_time":getattr(a,"hit_time",""),"anchor_time":a.anchor_time,
            "lead_minutes":a.lead_minutes,"case":bool(str(getattr(a,"hit_time","")) not in ("", "nan")),
            "drawdown":a.current_drawdown,"session":a.premarket_or_regular,"surge_band":a.surge_band,
            "elapsed":a.elapsed,"source_index":ix})
    return (np.vstack(rows) if rows else np.empty((0,len(channels)*20))),pd.DataFrame(meta)


def discover_clusters(d: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    # Learn on train crash events only, then apply the frozen representation to
    # train/validation cases and matched no-crash controls.
    cases_all=event_anchors(d,20)
    cases_all=cases_all[cases_all.current_drawdown.lt(.10)].copy()
    train_cases=cases_all[cases_all.dataset_split.eq("train")].copy()
    controls=[]
    for split,seed in [("train",820),("validation",821)]:
        sub=d[d.dataset_split.eq(split)]
        c=cases_all[cases_all.dataset_split.eq(split)]
        controls.append(build_matched_controls(sub,c,20,seed=seed))
    control=pd.concat([x for x in controls if len(x)],ignore_index=True) if any(len(x) for x in controls) else pd.DataFrame()
    anchors=pd.concat([cases_all,control],ignore_index=True)
    channels=["return_1m","relative_volume_5m","bar_vwap_deviation","rsi","volatility_5m"]
    X,meta=sequence_matrix(d,anchors,channels)
    if len(meta)<50: raise RuntimeError(f"Too few contiguous 20-minute sequences: {len(meta)}")
    train_case=meta.dataset_split.eq("train") & meta.case
    ncase=int(train_case.sum())
    X_case=X[train_case.to_numpy()]
    # Standardization and representation are learned only from training crash precursors.
    scaler=RobustScaler(quantile_range=(10,90)).fit(X_case)
    Z=scaler.transform(X_case)
    pca=PCA(n_components=min(12,Z.shape[1],max(2,len(Z)-1)),svd_solver="randomized",random_state=41).fit(Z)
    P=pca.transform(Z)
    candidates=[]
    best=None
    max_k=min(6,max(1,len(P)//30))
    for k in range(1,max_k+1):
        gm=GaussianMixture(n_components=k,covariance_type="diag",reg_covar=1e-3,random_state=41,n_init=2,max_iter=150)
        gm.fit(P)
        row={"n_components":k,"bic":float(gm.bic(P)),"aic":float(gm.aic(P)),"converged":bool(gm.converged_)}
        candidates.append(row)
        if best is None or row["bic"]<best[0]: best=(row["bic"],gm,k)
    pd.DataFrame(candidates).to_csv(OUT/"cluster_model_selection.csv",index=False)
    k=best[2]; model=best[1]
    # Assign train and validation sequences using train-only scaler/PCA/GMM.
    Zall=scaler.transform(X); Pall=pca.transform(Zall)
    meta["cluster"]=-1; meta["cluster_probability"]=0.0
    ids=np.flatnonzero(meta.dataset_split.isin(["train","validation"]).to_numpy())
    probs=model.predict_proba(Pall[ids]); meta.loc[ids,"cluster"]=probs.argmax(axis=1); meta.loc[ids,"cluster_probability"]=probs.max(axis=1)
    meta.to_csv(OUT/"sequence_cluster_assignments.csv",index=False)
    report=[]
    for cl,g in meta[meta.cluster.ge(0)].groupby("cluster"):
        tr=g[g.dataset_split.eq("train")]; va=g[g.dataset_split.eq("validation")]
        ctrain=tr[tr.case]; ntrain=tr[~tr.case]; cval=va[va.case]; nval=va[~va.case]
        report.append({"cluster":int(cl),"train_case_n":len(ctrain),"train_control_n":len(ntrain),
            "train_case_fraction":len(ctrain)/len(tr) if len(tr) else np.nan,
            "validation_case_n":len(cval),"validation_control_n":len(nval),
            "validation_case_fraction":len(cval)/len(va) if len(va) else np.nan,
            "mean_lead_minutes":float(pd.to_numeric(ctrain.lead_minutes,errors="coerce").mean()) if len(ctrain) else np.nan,
            "median_lead_minutes":float(pd.to_numeric(ctrain.lead_minutes,errors="coerce").median()) if len(ctrain) else np.nan,
            "median_confidence":float(ctrain.cluster_probability.median()) if len(ctrain) else np.nan})
    report=pd.DataFrame(report); report.to_csv(OUT/"pattern_cluster_summary.csv",index=False)
    # Reuse the train-fitted scaler/PCA/GMM at 20, 10 and 5 minutes before hit.
    # The earliest qualifying lead is measured per event, not per repeated row.
    lead_frames=[]; coverage=[]
    for split,seed0 in [("train",1200),("validation",1300)]:
        sub=d[d.dataset_split.eq(split)]
        for lead in (20,10,5):
            c=event_anchors(d,lead)
            c=c[c.dataset_split.eq(split)&c.current_drawdown.lt(.10)].copy()
            ctrl=build_matched_controls(sub,c,lead,seed=seed0+lead)
            aa=pd.concat([c,ctrl],ignore_index=True)
            if aa.empty: continue
            xx,mm=sequence_matrix(d,aa,channels)
            coverage.append({"dataset_split":split,"lead_minutes":lead,"case_anchors":len(c),"control_anchors":len(ctrl),
                "complete_case_sequences":int(mm.case.sum()) if len(mm) else 0,"complete_control_sequences":int((~mm.case).sum()) if len(mm) else 0,
                "case_coverage":float(mm.case.sum()/len(c)) if len(c) else np.nan,
                "control_coverage":float((~mm.case).sum()/len(ctrl)) if len(ctrl) else np.nan})
            if not len(mm): continue
            pp=model.predict_proba(pca.transform(scaler.transform(xx)))
            mm["cluster"]=pp.argmax(axis=1); mm["cluster_probability"]=pp.max(axis=1)
            lead_frames.append(mm)
    lead_meta=pd.concat(lead_frames,ignore_index=True) if lead_frames else pd.DataFrame()
    pd.DataFrame(coverage).to_csv(OUT/"sequence_window_coverage.csv",index=False)
    lead_meta.to_csv(OUT/"sequence_cluster_lead_assignments.csv",index=False)
    lead_report=[]
    if len(lead_meta):
        q=lead_meta[lead_meta.cluster_probability.ge(.90)].copy()
        available_cases={}
        for split in ("train","validation"):
            all_cases=[]
            for lead in (20,10,5):
                e=event_anchors(d,lead)
                all_cases.append(e[e.dataset_split.eq(split)&e.current_drawdown.lt(.10)][["ticker","trading_date","hit_time"]])
            available_cases[split]=pd.concat(all_cases,ignore_index=True).drop_duplicates() if all_cases else pd.DataFrame()
        for (split,cl),g in lead_meta.groupby(["dataset_split","cluster"]):
            c=g[(g.case)&g.cluster_probability.ge(.90)]
            control=g[(~g.case)&g.cluster_probability.ge(.90)]
            total_case=available_cases[split]
            detected=c.groupby(["ticker","trading_date","hit_time"],as_index=False).lead_minutes.max() if len(c) else pd.DataFrame()
            total_ctrl=lead_meta[(lead_meta.dataset_split.eq(split))&(~lead_meta.case)][["ticker","trading_date"]].drop_duplicates()
            alert_ctrl=control[["ticker","trading_date"]].drop_duplicates()
            leads=detected.lead_minutes if len(detected) else pd.Series(dtype=float)
            lead_report.append({"dataset_split":split,"cluster":int(cl),"confidence_cutoff":.90,
                "case_events_with_pattern":len(detected),"case_events_available":len(total_case),
                "case_event_detection_rate":len(detected)/len(total_case) if len(total_case) else np.nan,
                "control_ticker_days_with_pattern":len(alert_ctrl),"control_ticker_days_available":len(total_ctrl),
                "control_pattern_rate":len(alert_ctrl)/len(total_ctrl) if len(total_ctrl) else np.nan,
                "mean_first_pattern_lead_min":float(leads.mean()) if len(leads) else np.nan,
                "median_first_pattern_lead_min":float(leads.median()) if len(leads) else np.nan})
    lead_summary=pd.DataFrame(lead_report); lead_summary.to_csv(OUT/"pattern_cluster_lead_summary.csv",index=False)
    return meta,report,pd.DataFrame(candidates)


def make_plots(samples: pd.DataFrame, stats: pd.DataFrame, clusters: pd.DataFrame, cluster_report: pd.DataFrame) -> None:
    if not samples.empty:
        # 20-minute trajectory changes from matched event anchors; separate pre-drop vs already-falling.
        fields=["return_1m","relative_volume_5m","trading_value_ratio_5m","rsi","bar_vwap_deviation","volatility_5m","current_drawdown_from_running_high"]
        fig,axs=plt.subplots(4,2,figsize=(14,13)); axs=axs.ravel()
        for ax,f in zip(axs,fields):
            cols=[f"{f}_delta_{h}m" for h in (5,10,20)]
            g=samples[(samples.dataset_split.eq("train"))&(samples.lead_minutes==20)&samples.segment.eq("drawdown_lt10")]
            vals=[]
            for case in (True,False):
                sub=g[g.case.eq(case)]
                means=[pd.to_numeric(sub[c],errors="coerce").mean() for c in cols]
                ax.plot([5,10,20],means,marker="o",label="급락 전조" if case else "매칭 비급락")
                vals.extend(means)
            ax.set_title(f); ax.set_xlabel("관찰 창 (분)"); ax.grid(alpha=.25)
        for ax in axs[:-1]: ax.invert_xaxis()
        axs[0].legend(); axs[-1].axis("off"); fig.suptitle("급락 전 20분 표준화 지표 흐름과 매칭 비급락 경로"); fig.tight_layout()
        fig.savefig(OUT/"precursor_20m_trajectories.png",dpi=160); plt.close(fig)
        if not stats.empty:
            top=stats[(stats.dataset_split.eq("train"))&(stats.lead_minutes==20)&stats.segment.eq("drawdown_lt10")].sort_values("standardized_effect",key=lambda s:s.abs(),ascending=False).head(14)
            fig,ax=plt.subplots(figsize=(10,7)); y=np.arange(len(top))
            ax.barh(y-.18,top.case_mean,.35,label="급락 전조"); ax.barh(y+.18,top.control_mean,.35,label="매칭 비급락")
            ax.set_yticks(y,top.feature); ax.invert_yaxis(); ax.legend(); ax.set_title("급락·비급락 변화량 비교 (20분 전 anchor)"); ax.grid(axis="x",alpha=.25)
            fig.tight_layout(); fig.savefig(OUT/"matched_case_control_comparison.png",dpi=160); plt.close(fig)
    if not cluster_report.empty:
        fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(cluster_report))
        ax.bar(x-.18,cluster_report.train_case_fraction,.35,label="train 급락 전조 비중")
        ax.bar(x+.18,cluster_report.validation_case_fraction,.35,label="validation 급락 전조 비중")
        ax.set_xticks(x,cluster_report.cluster); ax.set_xlabel("train에서 BIC로 선택된 군집"); ax.set_ylabel("군집 내 급락 전조 비중")
        ax.legend(); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(OUT/"pattern_cluster_frequency.png",dpi=160); plt.close(fig)
        lead_path=OUT/"pattern_cluster_lead_summary.csv"
        if lead_path.is_file():
            lead=pd.read_csv(lead_path)
            fig,ax=plt.subplots(figsize=(10,5)); labels=[]; case_rates=[]; control_rates=[]
            for r in lead.itertuples(index=False):
                labels.append(f"{r.dataset_split} · C{r.cluster}")
                case_rates.append(r.case_event_detection_rate); control_rates.append(r.control_pattern_rate)
            x=np.arange(len(labels)); ax.bar(x-.18,case_rates,.36,label="급락 이벤트에서 패턴 출현")
            ax.bar(x+.18,control_rates,.36,label="비급락 ticker-day에서 패턴 출현")
            ax.set_xticks(x,labels); ax.set_ylim(0,1); ax.set_ylabel("출현 비율 (posterior ≥0.90)")
            ax.set_title("패턴별 급락·비급락 출현과 구분력"); ax.legend(); ax.grid(axis="y",alpha=.25)
            fig.tight_layout(); fig.savefig(OUT/"pattern_case_control_frequency.png",dpi=160); plt.close(fig)


def make_precursor_trajectories(d: pd.DataFrame) -> pd.DataFrame:
    """Post-hoc aligned trajectories from 20 to 1 minutes before hit; controls get pseudo-anchor."""
    values=[]
    fields=["return_1m","relative_volume_5m","trading_value_ratio_5m","rsi","bar_vwap_deviation","volatility_5m","current_drawdown_from_running_high"]
    for split,seed in [("train",909),("validation",910)]:
        cases=event_anchors(d,20)
        cases=cases[cases.dataset_split.eq(split)&cases.current_drawdown.lt(.10)].copy()
        controls=build_matched_controls(d[d.dataset_split.eq(split)],cases,20,seed)
        for label,anchors in [(1,cases),(0,controls)]:
            for a in anchors.itertuples(index=False):
                start=d.loc[int(a.source_index),"prediction_utc"]
                for step in range(20):
                    group=_GROUP_INDEX.get((str(a.ticker),str(a.trading_date)))
                    if group is None: continue
                    group_ids,times=group; pos=int(np.searchsorted(times,(start+pd.Timedelta(minutes=step)).value))
                    if pos>=len(times) or times[pos]!=(start+pd.Timedelta(minutes=step)).value: continue
                    ix=int(group_ids[pos])
                    r=d.loc[ix]
                    rec={"dataset_split":split,"case":label,"ticker":a.ticker,"trading_date":a.trading_date,
                         "relative_minute":step-20,"minutes_before_hit":20-step,"premarket_or_regular":r.premarket_or_regular,
                         "surge_band":r.surge_band}
                    for f in fields: rec[f]=pd.to_numeric(pd.Series([r[f]]),errors="coerce").iloc[0]
                    values.append(rec)
    tr=pd.DataFrame(values)
    if tr.empty: return tr
    params={}
    for f in fields:
        ref=tr[tr.dataset_split.eq("train")][f].astype(float)
        mu=float(ref.mean()); sd=float(ref.std(ddof=1)) or 1.0
        params[f]=(mu,sd); tr[f"z_{f}"]=(tr[f]-mu)/sd
    tr.to_csv(OUT/"matched_20m_trajectories.csv.gz",index=False,compression="gzip")
    (OUT/"trajectory_train_scaling.json").write_text(json.dumps({f:{"mean":m,"std":s} for f,(m,s) in params.items()},indent=2),encoding="utf-8")
    fig,axs=plt.subplots(4,2,figsize=(14,13)); axs=axs.ravel()
    for ax,f in zip(axs,fields):
        col=f"z_{f}"
        for split,case,label,color in [("train",1,"급락 전조·train","#b2182b"),("train",0,"매칭 비급락·train","#2166ac"),
                                       ("validation",1,"급락 전조·validation","#ef8a62"),("validation",0,"매칭 비급락·validation","#67a9cf")]:
            sub=tr[(tr.dataset_split.eq(split))&tr.case.eq(case)]
            agg=sub.groupby("minutes_before_hit")[col].agg(["mean","sem"]).sort_index()
            if len(agg):
                ax.plot(agg.index,agg["mean"],label=label,color=color,ls="-" if split=="train" else "--")
                ax.fill_between(agg.index,agg["mean"]-agg["sem"],agg["mean"]+agg["sem"],color=color,alpha=.08)
        ax.axvline(10,color="gray",lw=.8,ls=":"); ax.set_title(f); ax.set_xlabel("급락 임계값 도달까지 남은 분"); ax.grid(alpha=.2)
        ax.invert_xaxis()
    axs[0].legend(fontsize=7); axs[-1].axis("off")
    fig.suptitle("급락 전 20분 표준화 지표 흐름과 매칭 비급락 경로")
    fig.tight_layout(); fig.savefig(OUT/"precursor_20m_trajectories.png",dpi=160); plt.close(fig)
    return tr


def make_stock_examples(d: pd.DataFrame, clusters: pd.DataFrame) -> list[dict]:
    examples=[]
    cand=clusters[(clusters.case)&clusters.dataset_split.eq("validation")].copy()
    if cand.empty: cand=clusters[(clusters.case)&clusters.dataset_split.eq("train")].copy()
    if cand.empty: return examples
    for cl,g in cand.groupby("cluster"):
        row=g.sort_values("cluster_probability",ascending=False).iloc[0]
        ticker=str(row.ticker); date=str(row.trading_date); hit=pd.Timestamp(row.hit_time)
        p=RAW_DIR / hit.strftime("%Y") / hit.strftime("%m") / f"{date}.csv.gz"
        if not p.is_file(): continue
        # Read only the selected day from local compressed raw data and retain one ticker.
        pieces=[]
        for chunk in pd.read_csv(p,compression="gzip",usecols=["ticker","open","high","low","close","volume","window_start"],chunksize=500_000):
            hit_chunk=chunk[chunk.ticker.eq(ticker)]
            if not hit_chunk.empty: pieces.append(hit_chunk)
        if not pieces: continue
        raw=pd.concat(pieces,ignore_index=True)
        if raw.empty: continue
        raw["time_utc"]=pd.to_datetime(raw.window_start,unit="ns",utc=True,errors="coerce")
        raw["time_et"]=raw.time_utc.dt.tz_convert("America/New_York")
        h=hit.tz_convert("America/New_York") if hit.tzinfo else hit.tz_localize("America/New_York")
        raw=raw[(raw.time_et>=h-pd.Timedelta(minutes=30))&(raw.time_et<=h+pd.Timedelta(minutes=15))]
        if raw.empty: continue
        fig,ax=plt.subplots(figsize=(10,4)); ax.plot(raw.time_et,raw.close,color="#204a87",lw=1.3)
        ax.fill_between(raw.time_et,raw.low,raw.high,color="#729fcf",alpha=.2)
        ax.axvline(h,color="red",ls="--",label="최초 급락 임계값 도달")
        ax.set_title(f"실제 분봉 예시: {ticker} {date}, cluster {cl} (validation)")
        ax.set_xlabel("America/New_York"); ax.set_ylabel("가격 (USD)"); ax.grid(alpha=.2); ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
        path=OUT/f"example_cluster_{cl}_{ticker}_{date}.png"; fig.savefig(path,dpi=160); plt.close(fig)
        examples.append({"cluster":int(cl),"ticker":ticker,"trading_date":date,"path":path.name,"source":"local Massive minute Flat File"})
    (OUT/"representative_stock_charts.json").write_text(json.dumps(examples,indent=2,ensure_ascii=False),encoding="utf-8")
    return examples


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    print("Loading train/validation samples only",flush=True)
    d=load_data()
    print(f"rows={len(d):,}, feature construction complete ({len(PATTERN_FEATURES)} precursor features)",flush=True)
    # Event-time, matched-control analysis (discovery only uses train; validation anchors held for recurrence).
    samples,stats,matchcounts=paired_analysis(d)
    print("Matched precursor analysis complete",flush=True)
    cluster_meta,cluster_report,cluster_select=discover_clusters(d)
    print("Train-only sequence clustering complete",flush=True)
    metrics,importance=rolling_model_eval(d)
    print("Rolling validation model comparison complete",flush=True)
    make_plots(samples,stats,cluster_meta,cluster_report)
    trajectories=make_precursor_trajectories(d)
    charts=make_stock_examples(d,cluster_meta)
    # Concise machine-readable audit and report.
    audit={"source":str(DATA.relative_to(ROOT)),"source_split_rows_used":int(len(d)),"test_rows_loaded_into_analysis":0,
        "api_requests":0,"label":"Running High first -30% within next 10 minutes",
        "analysis_anchor":"exact prediction_time at 5/10/20 minutes before first hit; no interpolation",
        "controls":"ticker-days with no positive main-label sample; matched by year-month, session, point-in-time surge band, 15-minute elapsed-time bin, and drawdown band; without replacement",
        "pattern_discovery":"train-only; validation used only to assess recurrence; test never accessed",
        "matched_controls":"All controls are no-positive ticker-days; matching strata are month, session, point-in-time surge band, 15-minute elapsed-time bin and drawdown bin; exact lags only, no interpolation",
        "trajectory_rows":int(len(trajectories)),
        "clusters":"RobustScaler + PCA + diagonal GaussianMixture; component count selected by minimum BIC among 1..min(6, train_sequence_count/30); train-only fit",
        "models":"Existing saved 18-feature RF (fixed .27570) plus a fair refit comparison: 18-feature RF vs 18+precursor-feature RF, same 40-tree max_depth=10 estimator, same deterministic train-only 100k cap (all positives retained; random negative sample), identical rolling date folds, 80/20 inner chronological calibration, 2.5% inner FAR cap",
        "outer_far_guardrail":"Outer FAR >5% is reported as a constraint breach and never used for retuning.",
        "intrabar_order_assumption":False,"lag_policy":"Exact completed-minute lags only; missing/irregular lags retained as NaN",
        "new_features":PATTERN_FEATURES,"chart_examples":charts}
    (OUT/"analysis_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    train_top=stats[(stats.dataset_split.eq("train"))&(stats.lead_minutes.eq(20))&stats.segment.eq("drawdown_lt10")].assign(abs_effect=lambda x:x.standardized_effect.abs()).sort_values("abs_effect",ascending=False).head(12) if len(stats) else pd.DataFrame()
    train_names=train_top.feature.tolist() if len(train_top) else []
    validation_recur=stats[(stats.dataset_split.eq("validation"))&(stats.lead_minutes.eq(20))&stats.segment.eq("drawdown_lt10")&stats.feature.isin(train_names)] if len(stats) else pd.DataFrame()
    recurring=train_top.merge(validation_recur[["feature","standardized_effect","case_n","control_n","p_bh"]].rename(columns={"standardized_effect":"validation_effect","case_n":"validation_case_n","control_n":"validation_control_n","p_bh":"validation_p_bh"}),on="feature",how="left",suffixes=("_train","_validation")) if len(train_top) else pd.DataFrame()
    summary=[]
    for method,g in metrics.groupby("method",sort=False):
        summary.append({"method":method,"mean_PR_AUC":g.pr_auc.mean(),
            "weighted_event_detection":g.detected_positive_ticker_days.sum()/max(1,g.positive_ticker_days.sum()),
            "mean_FAR_ticker_day":g.false_alarm_ticker_day_rate.mean(),"max_FAR_ticker_day":g.false_alarm_ticker_day_rate.max(),
            "mean_fold_median_lead_min":g.lead_median_minutes.mean(),"folds_over_5pct_FAR":int((g.false_alarm_ticker_day_rate>.05).sum())})
    summary=pd.DataFrame(summary)
    cluster_leads=pd.read_csv(OUT/"pattern_cluster_lead_summary.csv") if (OUT/"pattern_cluster_lead_summary.csv").is_file() else pd.DataFrame()
    seq_coverage=pd.read_csv(OUT/"sequence_window_coverage.csv") if (OUT/"sequence_window_coverage.csv").is_file() else pd.DataFrame()
    report=["# Pre-crash precursor pattern analysis", "", "Exploratory analysis uses only train and validation dates. Pattern discovery/normalization/clustering use train only; validation assesses recurrence and rolling predictive utility. The original test split is excluded and no API calls were made.", "",
        "## Matched samples", matchcounts.to_markdown(index=False) if len(matchcounts) else "No valid matched samples.", "",
        "## Train-discovered differences (drawdown <10%, 20-minute pre-hit anchor)",
        (train_top.drop(columns="abs_effect").to_markdown(index=False) if len(train_top) else "No sufficient rows."), "",
        "## Validation recurrence for train-selected signals", (recurring.to_markdown(index=False) if len(recurring) else "No matching validation statistics."), "",
        "Train discovery used many correlated indicators and windows; paired case-control signed-rank tests were BH-adjusted within each split/window/group and no train effect survives BH correction (see adjusted p-values). Effect directions are exploratory, not causal.", "",
        "## Cluster model selection by train BIC", cluster_select.to_markdown(index=False), "",
        "## Pattern recurrence", cluster_report.to_markdown(index=False) if len(cluster_report) else "No clusters.", "",
        "## Earliest pattern warning lead and non-crash occurrence (posterior >=0.90)", cluster_leads.to_markdown(index=False) if len(cluster_leads) else "No lead assignments.", "",
        "## Complete 20-minute sequence coverage", seq_coverage.to_markdown(index=False) if len(seq_coverage) else "No coverage table.", "",
        "## Rolling preemptive validation", metrics.to_markdown(index=False), "",
        "## Aggregate validation comparison", summary.to_markdown(index=False), "",
        "## Pattern feature importance", (importance[importance.feature_group.eq("pattern")].groupby("feature",as_index=False).importance.mean().sort_values("importance",ascending=False).head(15).to_markdown(index=False) if len(importance) else "No importance output."), "",
        "## Visuals", "- `precursor_20m_trajectories.png`: aligned standardized 20-minute lead-up path, train discovery and validation recurrence.", "- `matched_case_control_comparison.png`: matched crash/non-crash change comparison.", "- `pattern_cluster_frequency.png`: cluster composition in train and validation.", "- `pattern_case_control_frequency.png`: cluster hit rate in cases versus non-crash ticker-days.", "- `example_cluster_*.png`: actual local 1-minute stock bars for validation examples.", ""]
    (OUT/"precrash_patterns_report.md").write_text("\n".join(report),encoding="utf-8")
    print(metrics[["fold","method","pr_auc","event_detection_rate","false_alarm_ticker_day_rate","lead_median_minutes"]].to_string(index=False),flush=True)
    print(f"results={OUT}",flush=True)


if __name__=="__main__":
    warnings.filterwarnings("ignore",category=FutureWarning)
    main()
