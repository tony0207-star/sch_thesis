"""Model comparison and false-alarm calibration on local predictions."""

from __future__ import annotations

import argparse

import hashlib

import json

import os

import sys

import time

from datetime import datetime, timezone

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import numpy as np

import pandas as pd

from sklearn.metrics import average_precision_score, precision_recall_fscore_support

BASE = ROOT / "outputs" / "experiments"

OLD = BASE / "final_deep_research_20261018"

DEEP = BASE / "final_deep_learning_extension_20261018"

OUT = BASE / "final_model_selection_20261019"

KEY = ["ticker", "trading_date", "prediction_time_et"]

BUDGETS = [.01, .02, .03, .05, .07, .10]

CORE = ["cnn_30m", "lstm_30m", "lightgbm", "random_forest"]

EXTRA = ["xgboost", "gru_15m", "gru_30m", "tcn_15m", "tcn_30m", "transformer_15m", "transformer_30m"]

MODELS = CORE + EXTRA

def atomic_csv(path: Path, frame: pd.DataFrame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    frame.to_csv(tmp, index=False, compression="gzip" if path.suffix==".gz" else None)
    os.replace(tmp, path)

def src_pred(model,fold):
    if model in ("lightgbm","random_forest","xgboost"):
        return OLD/f"tables/model_predictions/label_10m_30pct_{model}_base_all_fold{fold}_cfg01.csv.gz"
    return DEEP/f"predictions/{model}_10m30pct_fold{fold}_cfg01.csv.gz"

def read_eval(model,fold):
    x=pd.read_csv(src_pred(model,fold),usecols=KEY+["label","probability","proactive_early_warning_eligible","first_hit_offset_minutes"])
    if x.duplicated(KEY).any(): raise ValueError(f"duplicate key {model} {fold}")
    return x.rename(columns={"probability":model})

def sample(fold):
    frames={m:read_eval(m,fold) for m in MODELS}
    ref=frames["cnn_30m"][KEY+["label","proactive_early_warning_eligible","first_hit_offset_minutes"]]
    for m,frame in frames.items():
        z=ref.merge(frame,on=KEY,how="inner",suffixes=("","_other"))
        if not z.label.eq(z.label_other).all() or not z.proactive_early_warning_eligible.eq(z.proactive_early_warning_eligible_other).all():
            raise ValueError(f"label or eligible mismatch {m} fold {fold}")
    b=ref.copy()
    for m in MODELS:
        b=b.merge(frames[m][KEY+[m]],on=KEY,how="left",validate="one_to_one")
    b=b.dropna(subset=CORE)
    b=b.loc[b.label.isin([0,1]) & b.proactive_early_warning_eligible.astype(bool)].copy()
    a_keys=read_eval("cnn_60m",fold)[KEY].merge(read_eval("cnn_15m",fold)[KEY],on=KEY,how="inner",validate="one_to_one")
    a=b.merge(a_keys,on=KEY,how="inner",validate="one_to_one")
    if not set(map(tuple,a[KEY].to_numpy())).issubset(set(map(tuple,b[KEY].to_numpy()))):raise ValueError("A not subset B")
    for name,x in (("A",a),("B",b)):
        atomic_csv(OUT/f"predictions/{name}_fold{fold}.csv.gz",x)
    return [OUT/f"predictions/A_fold{fold}.csv.gz",OUT/f"predictions/B_fold{fold}.csv.gz"]

def metric(frame, score, threshold):
    d=frame.copy();d["warning"]=d[score].ge(threshold)
    p,r,f,_=precision_recall_fscore_support(d.label,d.warning,average="binary",zero_division=0)
    pos=det=fa=0;leads=[];detkeys=[];fakeys=[]
    for key,g in d.groupby(["ticker","trading_date"],sort=False):
        yes=bool(g.label.eq(1).any())
        if yes:
            pos+=1;hits=g.loc[g.warning & g.label.eq(1)].sort_values("prediction_time_et")
            if len(hits):
                det+=1;detkeys.append(key)
                lead=pd.to_numeric(hits.iloc[0].first_hit_offset_minutes,errors="coerce")
                if pd.notna(lead):leads.append(float(lead))
        elif g.warning.any():fa+=1;fakeys.append(key)
    td=d.groupby(["ticker","trading_date"]).ngroups
    return {"rows":len(d),"positive_rows":int(d.label.sum()),"ticker_days":td,"positive_ticker_days":pos,
        "detected_events":det,"false_alarm_ticker_days":fa,"event_detection_rate":det/pos if pos else np.nan,
        "false_alarm_rate":fa/td if td else np.nan,"precision":float(p),"recall":float(r),"f1":float(f),
        "pr_auc":float(average_precision_score(d.label,d[score])) if d.label.nunique()==2 else np.nan,
        "median_lead_minutes":float(np.median(leads)) if leads else np.nan},detkeys,fakeys

def threshold_for_budget(frame, score, budget):
    neg=frame.groupby(["ticker","trading_date"],sort=False).filter(lambda g:not g.label.eq(1).any())
    maxima=neg.groupby(["ticker","trading_date"])[score].max().sort_values(ascending=False).to_numpy()
    n=frame.groupby(["ticker","trading_date"]).ngroups
    permitted=int(np.floor(budget*n))
    if len(maxima)==0:return 0.
    if permitted>=len(maxima):return 0.
    return float(np.nextafter(maxima[permitted],np.inf))

def cal_dates(fold):
    info=json.loads((OLD/f"tables/model_metrics/label_10m_30pct_lightgbm_base_all_fold{fold}_cfg01.json").read_text(encoding="utf-8"))
    return info["calibration_dates"],info["validation_dates"]

def deep_calibration(model,fold):
    import torch
    from torch.utils.data import Dataset,DataLoader
    from surge_crash_detection.research.sequence_models import MinuteSequenceNet
    length=int(model.split("_")[1].removesuffix("m"));kind=model.split("_")[0]
    index=pd.read_parquet(DEEP/f"artifacts/sequence_{length}m/index.parquet")
    lohi,_=cal_dates(fold);mask=index.trading_date.astype(str).between(*lohi)&index.sequence_usable.astype(bool)
    ids=np.flatnonzero(mask).astype(np.int64)
    values=np.load(DEEP/f"artifacts/sequence_{length}m/values.npy",mmap_mode="r")
    masks=np.load(DEEP/f"artifacts/sequence_{length}m/mask.npy",mmap_mode="r")
    jid=f"{kind}_{length}m_10m30pct_fold{fold}_cfg01"
    state=torch.load(DEEP/f"models/{jid}_best.pt",map_location="cpu",weights_only=False)
    net=MinuteSequenceNet(kind);net.load_state_dict(state["model"]);net.eval();torch.set_num_threads(min(4,os.cpu_count() or 1))
    mean=np.asarray(state["mean"],np.float32);std=np.asarray(state["std"],np.float32)
    class Rows(Dataset):
        def __len__(self):return len(ids)
        def __getitem__(self,i):
            v=np.asarray(values[int(ids[i])],np.float32).copy();m=np.asarray(masks[int(ids[i])],np.float32).copy()
            v=(v-mean)/std;v*=m[:,None]
            return torch.from_numpy(v),torch.from_numpy(m)
    scores=[]
    with torch.no_grad():
        for x,m in DataLoader(Rows(),batch_size=1024,num_workers=0):
            scores.extend(torch.sigmoid(net(x,m)).numpy())
    d=index.iloc[ids][KEY+["label_value","proactive_early_warning_eligible"]].copy()
    d=d.rename(columns={"label_value":"label"});d[model]=scores
    return d

def tab_calibration(model,fold,matrix):
    import joblib
    stem=f"label_10m_30pct_{model}_base_all_fold{fold}_cfg01"
    bundle=joblib.load(OLD/f"models/folds/{stem}.joblib")
    lohi,_=cal_dates(fold)
    d=matrix.loc[matrix.trading_date.astype(str).between(*lohi),KEY+["label_value","proactive_early_warning_eligible"]+bundle["feature_order"]].copy()
    d[model]=bundle["pipeline"].predict_proba(d[bundle["feature_order"]])[:,1]
    return d[KEY+["label_value","proactive_early_warning_eligible",model]].rename(columns={"label_value":"label"})

def calibration(fold):
    matrix=pd.read_parquet(OLD/"artifacts/model_matrix/train_10m_30pct.parquet")
    offsets=matrix[KEY+["first_hit_offset_minutes"]]
    tab={m:tab_calibration(m,fold,matrix) for m in ("lightgbm","random_forest","xgboost")}
    deep={m:deep_calibration(m,fold) for m in ("cnn_30m","lstm_30m","gru_15m","gru_30m","tcn_15m","tcn_30m","transformer_15m","transformer_30m")}
    ref=deep["cnn_30m"][KEY+["label","proactive_early_warning_eligible"]]
    b=ref.copy()
    for m,x in {**tab,**deep}.items():b=b.merge(x[KEY+[m]],on=KEY,how="left",validate="one_to_one")
    b=b.merge(offsets,on=KEY,how="left",validate="one_to_one").dropna(subset=CORE)
    b=b.loc[b.label.isin([0,1])&b.proactive_early_warning_eligible.astype(bool)].copy()
    a_keys=pd.read_parquet(DEEP/"artifacts/sequence_60m/index.parquet",columns=KEY+["sequence_usable"])
    a15=pd.read_parquet(DEEP/"artifacts/sequence_15m/index.parquet",columns=KEY+["sequence_usable"])
    common=a_keys.loc[a_keys.sequence_usable.astype(bool),KEY].merge(a15.loc[a15.sequence_usable.astype(bool),KEY],on=KEY,how="inner",validate="one_to_one")
    a=b.merge(common,on=KEY,how="inner",validate="one_to_one")
    for name,x in (("A",a),("B",b)):atomic_csv(OUT/f"predictions/{name}_calibration_fold{fold}.csv.gz",x)
    return [OUT/f"predictions/A_calibration_fold{fold}.csv.gz",OUT/f"predictions/B_calibration_fold{fold}.csv.gz"]

def add_ensembles(d):
    d=d.copy()
    d["soft_cnn_lgbm"]=(d.cnn_30m+d.lightgbm)/2
    d["weighted_cnn_lgbm"]=(d.cnn_30m+3*d.lightgbm)/4
    d["soft_cnn_lstm_lgbm"]=(d.cnn_30m+d.lstm_30m+d.lightgbm)/3
    d["conditional_cnn_premarket_lgbm_regular"]=np.where(d.prediction_time_et.astype(str).str.slice(11,16)<"09:30",d.cnn_30m,d.lightgbm)
    return d

def compare(fold):
    rows=[];ensemble_pred=[]
    for sample_name in ("A","B"):
        cal=add_ensembles(pd.read_csv(OUT/f"predictions/{sample_name}_calibration_fold{fold}.csv.gz"))
        ev=add_ensembles(pd.read_csv(OUT/f"predictions/{sample_name}_fold{fold}.csv.gz"))
        if cal.trading_date.max()>=ev.trading_date.min():raise ValueError("non-chronological calibration")
        ens=["soft_cnn_lgbm","weighted_cnn_lgbm","soft_cnn_lstm_lgbm","conditional_cnn_premarket_lgbm_regular"]
        for m in CORE+EXTRA+ens:
            cc=cal.dropna(subset=[m]);ee=ev.dropna(subset=[m])
            if not len(cc) or not len(ee):continue
            for budget in BUDGETS:
                threshold=threshold_for_budget(cc,m,budget)
                cm,_,_=metric(cc,m,threshold);em,_,_=metric(ee,m,threshold)
                rows.append({"fold":fold,"sample":sample_name,"model":m,"budget":budget,"threshold":threshold,
                    "calibration_start":cc.trading_date.min(),"calibration_end":cc.trading_date.max(),
                    "evaluation_start":ee.trading_date.min(),"evaluation_end":ee.trading_date.max(),
                    "base_sample_rows":len(ev),"model_coverage_pct":len(ee)/len(ev),
                    "strictly_same_sample":len(ee)==len(ev),
                    "calibration_false_alarm_rate":cm["false_alarm_rate"],**em})
        ensemble_pred.append(ev[KEY+["label","first_hit_offset_minutes","soft_cnn_lgbm","weighted_cnn_lgbm","soft_cnn_lstm_lgbm","conditional_cnn_premarket_lgbm_regular"]].assign(sample=sample_name))
    out=OUT/f"tables/fold{fold}_comparison.csv";atomic_csv(out,pd.DataFrame(rows))
    pred=OUT/f"predictions/fold{fold}_ensemble_scores.csv.gz";atomic_csv(pred,pd.concat(ensemble_pred,ignore_index=True))
    return [out,pred]

def coverage():
    rows=[];sessions=[]
    for f in (1,2,3):
        b=pd.read_csv(OUT/f"predictions/B_fold{f}.csv.gz");a=pd.read_csv(OUT/f"predictions/A_fold{f}.csv.gz")
        for name,d in (("A",a),("B",b)):
            rows.append({"fold":f,"sample":name,"rows":len(d),"ticker_days":d.groupby(["ticker","trading_date"]).ngroups,
                "positive_rows":int(d.label.sum()),"positive_ticker_days":int(d.groupby(["ticker","trading_date"]).label.max().sum())})
        full=read_eval("random_forest",f)
        full=full.loc[full.label.isin([0,1])&full.proactive_early_warning_eligible.astype(bool)]
        for segment,lo,hi in (("early_premarket","04:00","05:00"),("premarket","04:00","09:30"),("regular","09:30","16:00")):
            times=full.prediction_time_et.astype(str).str.slice(11,16)
            baseline=full.loc[times.ge(lo)&times.lt(hi)]
            for name,d in (("A",a),("B",b)):
                tt=d.prediction_time_et.astype(str).str.slice(11,16)
                selected=d.loc[tt.ge(lo)&tt.lt(hi)]
                sessions.append({"fold":f,"sample":name,"session":segment,"baseline_rows":len(baseline),"available_rows":len(selected),
                    "available_row_pct":len(selected)/len(baseline) if len(baseline) else np.nan,
                    "baseline_ticker_days":baseline.groupby(["ticker","trading_date"]).ngroups,
                    "available_ticker_days":selected.groupby(["ticker","trading_date"]).ngroups})
    p=OUT/"tables/sample_coverage.csv";atomic_csv(p,pd.DataFrame(rows))
    p2=OUT/"tables/sample_coverage_by_session.csv";atomic_csv(p2,pd.DataFrame(sessions))
    return [p,p2]

def paired():
    rows=[];details=[];sessions=[]
    table=pd.read_csv(OUT/"tables/final_model_comparison.csv")
    for sample_name in ("A","B"):
        for fold in (1,2,3):
            d=pd.read_csv(OUT/f"predictions/{sample_name}_fold{fold}.csv.gz")
            for budget in BUDGETS:
                for left,right in (("cnn_30m","lstm_30m"),("cnn_30m","lightgbm"),("lightgbm","soft_cnn_lgbm")):
                    if right not in d.columns:d=add_ensembles(d)
                    t1=float(table.query("sample==@sample_name and fold==@fold and budget==@budget and model==@left").threshold.iloc[0])
                    t2=float(table.query("sample==@sample_name and fold==@fold and budget==@budget and model==@right").threshold.iloc[0])
                    _,yes1,fa1=metric(d,left,t1);_,yes2,fa2=metric(d,right,t2)
                    a=set(yes1);b=set(yes2)
                    rows.append({"sample":sample_name,"fold":fold,"budget":budget,"left":left,"right":right,
                        "both_detected":len(a&b),"left_only":len(a-b),"right_only":len(b-a),
                        "neither":int(d.groupby(["ticker","trading_date"]).label.max().sum())-len(a|b),
                        "left_false_alarm_days":len(fa1),"right_false_alarm_days":len(fa2)})
            for model in ("cnn_30m","lstm_30m","lightgbm","random_forest","weighted_cnn_lgbm"):
                if model not in d:d=add_ensembles(d)
                threshold=float(table.query("sample==@sample_name and fold==@fold and budget==0.03 and model==@model").threshold.iloc[0])
                for (ticker,date),g in d.groupby(["ticker","trading_date"],sort=False):
                    if not g.label.eq(1).any():continue
                    hit=g.loc[g.label.eq(1)&g[model].ge(threshold)].sort_values("prediction_time_et")
                    details.append({"sample":sample_name,"fold":fold,"model":model,"budget":.03,"ticker":ticker,"trading_date":date,
                        "detected":int(bool(len(hit))),"first_warning_time_et":hit.iloc[0].prediction_time_et if len(hit) else "",
                        "lead_minutes":float(hit.iloc[0].first_hit_offset_minutes) if len(hit) and pd.notna(hit.iloc[0].first_hit_offset_minutes) else np.nan})
                if sample_name=="B":
                    for session,lo,hi in (("premarket","04:00","09:30"),("regular","09:30","16:00")):
                        tm=d.prediction_time_et.astype(str).str.slice(11,16)
                        s=d.loc[tm.ge(lo)&tm.lt(hi)]
                        sm,_,_=metric(s,model,threshold)
                        sessions.append({"fold":fold,"model":model,"budget":.03,"session":session,**sm})
    p=OUT/"tables/paired_model_comparison.csv";atomic_csv(p,pd.DataFrame(rows))
    p2=OUT/"tables/event_warning_details.csv";atomic_csv(p2,pd.DataFrame(details))
    p3=OUT/"tables/session_performance.csv";atomic_csv(p3,pd.DataFrame(sessions))
    return [p,p2,p3]

def bootstrap():
    # Fold-stratified paired ticker-day resampling; never resample individual minutes.
    tbl=pd.read_csv(OUT/"tables/final_model_comparison.csv")
    rng=np.random.default_rng(20261019);rows=[]
    for sample_name in ("A","B"):
        for budget in (.03,.05,.07,.10):
            deltas=[]
            fold_groups=[]
            for fold in (1,2,3):
                d=pd.read_csv(OUT/f"predictions/{sample_name}_fold{fold}.csv.gz")
                d=add_ensembles(d)
                ts={m:float(tbl.query("sample==@sample_name and budget==@budget and fold==@fold and model==@m").threshold.iloc[0]) for m in ("cnn_30m","lstm_30m","lightgbm","weighted_cnn_lgbm")}
                g=d.groupby(["ticker","trading_date"],sort=False)
                per=[]
                for _,z in g:
                    if not z.label.eq(1).any():continue
                    per.append([int((z.label.eq(1)&z.cnn_30m.ge(ts["cnn_30m"])).any()),
                                int((z.label.eq(1)&z.lstm_30m.ge(ts["lstm_30m"])).any()),
                                int((z.label.eq(1)&z.lightgbm.ge(ts["lightgbm"])).any()),
                                int((z.label.eq(1)&z.weighted_cnn_lgbm.ge(ts["weighted_cnn_lgbm"])).any())])
                fold_groups.append(np.asarray(per,dtype=int))
            for pair in ((0,1,"cnn_minus_lstm"),(2,0,"lightgbm_minus_cnn"),(3,2,"weighted_ensemble_minus_lightgbm")):
                vals=[]
                for _ in range(2000):
                    pooled=[]
                    for z in fold_groups:
                        if len(z):pooled.append(z[rng.integers(0,len(z),len(z))])
                    q=np.concatenate(pooled);vals.append(float(np.mean(q[:,pair[0]]-q[:,pair[1]])))
                original=np.concatenate(fold_groups)
                rows.append({"sample":sample_name,"budget":budget,"contrast":pair[2],"n_positive_ticker_days":len(original),
                    "detected_rate_difference":float(np.mean(original[:,pair[0]]-original[:,pair[1]])),
                    "ci_low":float(np.quantile(vals,.025)),"ci_high":float(np.quantile(vals,.975))})
    p=OUT/"tables/paired_bootstrap.csv";atomic_csv(p,pd.DataFrame(rows));return [p]
