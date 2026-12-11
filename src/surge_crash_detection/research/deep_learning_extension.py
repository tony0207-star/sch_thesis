"""Minute sequence preparation, validation, and training with local experiment inputs."""

from __future__ import annotations

import collections

import gzip

import hashlib

import json

import os

import platform

import subprocess

import sys

import time

from pathlib import Path

import numpy as np

import pandas as pd

def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_csv(data: pd.DataFrame, path: Path, compression=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.partial")
    data.to_csv(tmp, index=False, compression=compression or ("gzip" if path.suffix == ".gz" else None))
    os.replace(tmp, path)

def _warning_metrics(frame: pd.DataFrame, threshold: float):
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support
    d = frame.loc[frame.proactive_early_warning_eligible.astype(bool) & frame.label.isin((0, 1))].copy()
    if not len(d): raise ValueError("No common proactive evaluation rows")
    d["warning"] = d.probability.ge(threshold)
    precision, recall, f1, _ = precision_recall_fscore_support(
        d.label, d.warning, average="binary", zero_division=0)
    groups = d.groupby(["ticker", "trading_date"], sort=False)
    positives = false_alarms = detected = 0
    leads = []
    for _, g in groups:
        event_positive = bool(g.label.eq(1).any())
        positives += event_positive
        if event_positive:
            hit = g.loc[g.warning & g.label.eq(1)].sort_values("prediction_time_et")
            if len(hit):
                detected += 1
                lead = pd.to_numeric(hit.iloc[0].first_hit_offset_minutes, errors="coerce")
                if pd.notna(lead): leads.append(float(lead))
        elif g.warning.any(): false_alarms += 1
    return {"rows": len(d), "positive_rows": int(d.label.sum()), "ticker_days": groups.ngroups,
            "positive_ticker_days": positives, "threshold": float(threshold),
            "pr_auc": float(average_precision_score(d.label, d.probability)),
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "event_detected": detected, "event_detection_rate": detected/positives if positives else np.nan,
            "false_alarm_ticker_days": false_alarms,
            "false_alarm_ticker_day_rate": false_alarms/groups.ngroups,
            "median_lead_minutes": float(np.median(leads)) if leads else np.nan}

SEQ_FEATURES = ["open_to_current_close", "high_to_current_close", "low_to_current_close",
                "close_to_current_close", "log1p_volume", "log1p_trading_value",
                "one_bar_return", "running_high_drawdown"]

def _extract_sequence(bars, prediction_ms: int, length: int):
    """Only exact minute starts before a prediction made after the current bar closes."""
    ts = np.asarray([int(b["t"]) for b in bars], dtype=np.int64)
    if len(ts) != len(np.unique(ts)): raise ValueError("duplicate raw minute timestamps")
    order = ts.argsort(); ts = ts[order]
    bars = [bars[int(i)] for i in order]
    end = prediction_ms - 60_000
    slot = np.arange(end-(length-1)*60_000, end+1, 60_000, dtype=np.int64)
    positions = np.searchsorted(ts, slot)
    found = (positions < len(ts)) & (ts[np.minimum(positions,len(ts)-1)] == slot) if len(ts) else np.zeros(length,bool)
    out = np.zeros((length,len(SEQ_FEATURES)), dtype=np.float32)
    mask = found.astype(np.uint8)
    if not found[-1]: return out,mask
    close = float(bars[int(positions[-1])]["c"])
    if close <= 0: return out,mask
    running = max(float(b["h"]) for b in bars[:int(positions[-1])+1])
    for i in np.flatnonzero(found):
        b = bars[int(positions[i])]
        prev = float(bars[int(positions[i])-1]["c"]) if positions[i] > 0 and ts[positions[i]-1] == slot[i]-60_000 else np.nan
        c = float(b["c"]); v = float(b.get("v",0))
        out[i] = [float(b["o"])/close-1,float(b["h"])/close-1,float(b["l"])/close-1,
                  c/close-1,np.log1p(max(v,0)),np.log1p(max(v*c,0)),
                  c/prev-1 if np.isfinite(prev) and prev>0 else 0,
                  1-c/running if running>0 else 0]
    return out,mask

def _indexed_bars(bars):
    ts=np.asarray([int(b["t"]) for b in bars],dtype=np.int64)
    if len(ts)!=len(np.unique(ts)):raise ValueError("duplicate raw minute timestamps")
    order=ts.argsort();ts=ts[order]
    cols={name:np.asarray([float(b[key]) for b in bars],dtype=np.float64)[order]
          for name,key in (("open","o"),("high","h"),("low","l"),("close","c"),("volume","v"))}
    cols["running_high"]=np.maximum.accumulate(cols["high"])
    return ts,cols

def _extract_indexed_sequence(indexed, prediction_ms: int, length: int):
    ts,cols=indexed
    slot=np.arange(prediction_ms-length*60_000,prediction_ms,60_000,dtype=np.int64)
    positions=np.searchsorted(ts,slot)
    found=(positions<len(ts)) & (ts[np.minimum(positions,len(ts)-1)]==slot) if len(ts) else np.zeros(length,bool)
    out=np.zeros((length,len(SEQ_FEATURES)),dtype=np.float32);mask=found.astype(np.uint8)
    if not found[-1]:return out,mask
    where=positions[found];current=float(cols["close"][positions[-1]])
    if current<=0:return out,mask
    c=cols["close"][where];v=cols["volume"][where]
    prev_index=np.maximum(where-1,0)
    has_prev=(where>0)&(ts[prev_index]==slot[found]-60_000)&(cols["close"][prev_index]>0)
    returns=np.zeros(len(where));returns[has_prev]=c[has_prev]/cols["close"][prev_index[has_prev]]-1
    out[found]=np.column_stack((cols["open"][where]/current-1,cols["high"][where]/current-1,
        cols["low"][where]/current-1,c/current-1,np.log1p(np.maximum(v,0)),
        np.log1p(np.maximum(v*c,0)),returns,1-c/cols["running_high"][where])).astype(np.float32)
    return out,mask

def sequence_dataset(settings, exp: Path, old: Path, root: Path):
    """Disk-backed training-period sequences; no test rows or API requests."""
    from numpy.lib.format import open_memmap
    length=int(settings["minutes"])
    matrix=pd.read_parquet(old/"artifacts/model_matrix/train_10m_30pct.parquet",
                           columns=["ticker","trading_date","dataset_split","prediction_time_et","label_value",
                                    "proactive_early_warning_eligible"])
    if matrix.dataset_split.astype(str).str.lower().eq("test").any():
        raise ValueError("Test rows forbidden in sequence preparation")
    matrix=matrix.loc[matrix.label_value.isin((0,1))].reset_index(drop=True)
    if matrix.duplicated(["ticker","trading_date","prediction_time_et"]).any():
        raise ValueError("duplicate sample key")
    folder=exp/f"artifacts/sequence_{length}m";folder.mkdir(parents=True,exist_ok=True)
    valfile=folder/"values.npy";maskfile=folder/"mask.npy"
    vtmp=folder/"values.partial.npy";mtmp=folder/"mask.partial.npy"
    values=open_memmap(vtmp,mode="w+",dtype="float32",shape=(len(matrix),length,len(SEQ_FEATURES)))
    masks=open_memmap(mtmp,mode="w+",dtype="uint8",shape=(len(matrix),length))
    found_current=np.zeros(len(matrix),dtype=bool)
    cache_errors=[]
    cache_root=root/"data/raw/massive/flat_screening_rest/minutes"
    for (ticker,day), ids in matrix.groupby(["ticker","trading_date"],sort=False).indices.items():
        source=cache_root/f"{ticker}_{day}_adjusted_true.json.gz"
        if not source.is_file():
            cache_errors.append({"ticker":ticker,"trading_date":day,"error":"cache absent"});continue
        try:
            with gzip.open(source,"rt",encoding="utf-8") as f: payload=json.load(f)
            if payload.get("adjusted") is not True: raise ValueError("cache is not adjusted=true")
            bars=payload.get("results") or []
            indexed=_indexed_bars(bars)
            for idx in ids:
                ptime=pd.Timestamp(matrix.at[int(idx),"prediction_time_et"])
                if ptime.tzinfo is None: raise ValueError("naive prediction time")
                arr,mask=_extract_indexed_sequence(indexed,int(ptime.tz_convert("UTC").value//1_000_000),length)
                values[idx]=arr;masks[idx]=mask;found_current[idx]=bool(mask[-1])
        except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError) as exc:
            cache_errors.append({"ticker":ticker,"trading_date":day,"error":str(exc)})
    values.flush();masks.flush();del values,masks
    os.replace(vtmp,valfile);os.replace(mtmp,maskfile)
    matrix["current_bar_observed"]=found_current
    observed=np.load(maskfile,mmap_mode="r").sum(axis=1)
    matrix["observed_window_minutes"]=observed
    matrix["complete_window"]=observed.eq(length) if isinstance(observed,pd.Series) else observed==length
    matrix["sequence_usable"]=found_current & (observed>=max(5,int(np.ceil(length*.8))))
    itmp=folder/"index.partial.parquet";matrix.to_parquet(itmp,index=False);os.replace(itmp,folder/"index.parquet")
    report={"window_minutes":length,"rows":len(matrix),"ticker_days":int(matrix.groupby(["ticker","trading_date"]).ngroups),
            "positive_rows":int(matrix.label_value.sum()),"current_bar_observed":int(found_current.sum()),
            "complete_window_rows":int((observed==length).sum()),"usable_rows":int(matrix.sequence_usable.sum()),
            "excluded_rows":int((~matrix.sequence_usable).sum()),"cache_error_count":len(cache_errors),
            "cache_errors_first_20":cache_errors[:20],"features":SEQ_FEATURES,
            "mask_rule":"Each prior ET minute slot is observed or masked; no future/adjacent-day fill",
            "split_rule":"existing train modeling matrix only; test not loaded",
            "normalization":"not fitted here; each fold trainer must fit on past training rows only",
            "first_timestamp_rule":"bar at prediction_time minus one minute is latest allowed input"}
    atomic_json(exp/f"reports/sequence_{length}m_validation.json",report)
    return {"validated":len(matrix)>0 and report["usable_rows"]>0 and not matrix.dataset_split.astype(str).str.lower().eq("test").any(),
            "usable_rows":report["usable_rows"],"cache_error_count":len(cache_errors)}

def sequence_validation(settings, exp: Path, old: Path, root: Path):
    reports=[json.loads((exp/f"reports/sequence_{n}m_validation.json").read_text(encoding="utf-8")) for n in (15,30,60)]
    failures=[]
    for r in reports:
        n=r["window_minutes"]
        x=np.load(exp/f"artifacts/sequence_{n}m/values.npy",mmap_mode="r")
        m=np.load(exp/f"artifacts/sequence_{n}m/mask.npy",mmap_mode="r")
        d=pd.read_parquet(exp/f"artifacts/sequence_{n}m/index.parquet")
        if x.shape!=(len(d),n,len(SEQ_FEATURES)) or m.shape!=(len(d),n): failures.append(f"shape {n}")
        if d.dataset_split.astype(str).str.lower().eq("test").any(): failures.append(f"test included {n}")
        if not np.isfinite(x[:min(len(x),100)]).all(): failures.append(f"non-finite {n}")
    gate={"passed":not failures,"failures":failures,"dataset_reports":reports,
          "note":"Data preparation does not use test; fold normalization and embargo must be checked again in training."}
    atomic_json(exp/"artifacts/sequence_gate.json",gate)
    (exp/"reports/sequence_dataset_audit.md").write_text(
        "# 시계열 데이터셋 검증\n\n"+"\n".join(
            f"- {r['window_minutes']}분: 사용 가능 {r['usable_rows']:,}/{r['rows']:,}, 원본 캐시 오류 {r['cache_error_count']}" for r in reports)+
        f"\n\n검증 결과: {'통과' if not failures else failures}. 결측 분봉은 0값과 별도 mask로 보존하며 학습 시 반드시 mask를 사용한다.\n",encoding="utf-8")
    return {"validated":True,"passed":not failures,"failures":failures}

def sequence_coverage_audit(settings, exp: Path, old: Path, root: Path):
    rows=[];errors=[]
    for n in (15,30,60):
        folder=exp/f"artifacts/sequence_{n}m"
        index=pd.read_parquet(folder/"index.parquet")
        values=np.load(folder/"values.npy",mmap_mode="r")
        masks=np.load(folder/"mask.npy",mmap_mode="r")
        for start in range(0,len(index),4096):
            end=min(start+4096,len(index));v=values[start:end];m=masks[start:end]
            if not np.isfinite(v).all():errors.append(f"nonfinite {n} {start}")
            if np.any((m!=0)&(m!=1)):errors.append(f"invalid mask {n} {start}")
            if np.any(v[m==0]!=0):errors.append(f"unmasked fabricated value {n} {start}")
        local=index.prediction_time_et.astype(str).str.extract(r"T(\d\d):(\d\d)").astype(int)
        minute=local[0]*60+local[1]
        segment=np.select([minute<300,minute<570],["04:00-05:00 ET","05:00-09:30 ET"],default="09:30-16:00 ET")
        index["session_segment"]=segment
        for group,d in index.groupby("session_segment"):
            rows.append({"length_minutes":n,"session_segment":group,"rows":len(d),
                         "usable_rows":int(d.sequence_usable.sum()),
                         "usable_pct":float(d.sequence_usable.mean()),
                         "complete_window_pct":float(d.complete_window.mean()),
                         "mean_observed_minutes":float(d.observed_window_minutes.mean())})
    table=pd.DataFrame(rows);atomic_csv(table,exp/"tables/sequence_coverage_by_session.csv")
    report={"all_sequence_arrays_finite":not errors,"errors":errors,"coverage_rows":len(table),
            "note":"At 04:00 ET no prior same-day 15/30/60-minute history exists; masked or excluded by the prespecified 80% observed-minute rule."}
    atomic_json(exp/"reports/sequence_full_array_quality.json",report)
    return {"validated":not errors and len(table)==9,"rows":len(table),"errors":errors[:5]}

def train_sequence_model(settings, exp: Path, old: Path, root: Path):
    import torch
    from torch.utils.data import Dataset,DataLoader
    from sklearn.metrics import average_precision_score
    from .sequence_models import MinuteSequenceNet
    if not json.loads((exp/"artifacts/sequence_gate.json").read_text(encoding="utf-8")).get("passed"):
        raise ValueError("Sequence validation gate failed")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    kind=settings["model"];length=int(settings["minutes"]);fold=int(settings["fold"])
    jid=f"{kind}_{length}m_10m30pct_fold{fold}_cfg01"
    folder=exp/f"artifacts/sequence_{length}m"
    index=pd.read_parquet(folder/"index.parquet")
    offsets=pd.read_parquet(old/"artifacts/model_matrix/train_10m_30pct.parquet",
                            columns=["ticker","trading_date","prediction_time_et","first_hit_offset_minutes"])
    index=index.merge(offsets,on=["ticker","trading_date","prediction_time_et"],how="left",validate="one_to_one")
    values=np.load(folder/"values.npy",mmap_mode="r")
    masks=np.load(folder/"mask.npy",mmap_mode="r")
    old_metrics=json.loads((old/f"tables/model_metrics/label_10m_30pct_lightgbm_base_all_fold{fold}_cfg01.json").read_text(encoding="utf-8"))
    dates=index.trading_date.astype(str)
    usable=index.sequence_usable.astype(bool)
    def period(name):
        lo,hi=old_metrics[name]
        return np.flatnonzero(usable & dates.between(lo,hi)).astype(np.int64)
    fit=period("fit_dates");cal=period("calibration_dates");val=period("validation_dates")
    if min(len(fit),len(cal),len(val))==0: raise ValueError("Empty chronological sequence fold")
    if not (dates.iloc[fit].max()<dates.iloc[cal].min()<dates.iloc[val].min()):
        raise ValueError("Non-chronological fold")
    # Fold-specific train-only normalization, excluding masked minute slots.
    totals=np.zeros(values.shape[2],np.float64);squares=totals.copy();counts=totals.copy()
    for start in range(0,len(fit),2048):
        ids=fit[start:start+2048];x=np.asarray(values[ids],np.float64);m=np.asarray(masks[ids],np.float64)[...,None]
        totals+=(x*m).sum((0,1));squares+=((x*x)*m).sum((0,1));counts+=m.sum((0,1))
    mean=totals/np.maximum(counts,1);std=np.sqrt(np.maximum(squares/np.maximum(counts,1)-mean*mean,1e-6))
    class Rows(Dataset):
        def __init__(self,ids):self.ids=ids
        def __len__(self):return len(self.ids)
        def __getitem__(self,j):
            i=int(self.ids[j]);x=np.asarray(values[i],np.float32).copy();m=np.asarray(masks[i],np.float32).copy()
            x=(x-mean.astype(np.float32))/std.astype(np.float32);x*=m[:,None]
            return torch.from_numpy(x),torch.from_numpy(m),torch.tensor(float(index.at[i,"label_value"]),dtype=torch.float32)
    model=MinuteSequenceNet(kind).to("cuda" if torch.cuda.is_available() else "cpu")
    device=next(model.parameters()).device
    train_loader=DataLoader(Rows(fit),batch_size=512,shuffle=True,num_workers=0)
    def predict(ids):
        model.eval();out=[]
        with torch.no_grad():
            for x,m,_ in DataLoader(Rows(ids),batch_size=1024,num_workers=0):
                out.extend(torch.sigmoid(model(x.to(device),m.to(device))).cpu().numpy())
        return np.asarray(out)
    pos=float(index.loc[fit,"label_value"].sum());neg=len(fit)-pos
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(20.,neg/max(pos,1)),device=device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.001)
    statefile=exp/f"models/{jid}_epoch.pt";bestfile=exp/f"models/{jid}_best.pt"
    torch.manual_seed(20261018+fold)
    begin_epoch=0;best=-1.;patience=0;history=[]
    if statefile.is_file():
        state=torch.load(statefile,map_location=device,weights_only=False)
        if state.get("job_id")!=jid:raise ValueError("Epoch checkpoint identity mismatch")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])
        if device.type=="cuda" and state.get("rng_cuda") is not None: torch.cuda.set_rng_state(state["rng_cuda"])
        begin_epoch=state["epoch"]+1;best=state["best_pr_auc"];patience=state["patience"];history=state["history"]
    for epoch in range(begin_epoch,8):
        model.train();losses=[]
        for x,m,y in train_loader:
            x=x.to(device);m=m.to(device);y=y.to(device)
            optimizer.zero_grad(set_to_none=True);logits=model(x,m);loss=loss_fn(logits,y)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
            losses.append(float(loss.item()))
        scores=predict(cal)
        pr=float(average_precision_score(index.loc[cal,"label_value"],scores))
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"calibration_pr_auc":pr})
        if pr>best+1e-4:
            best=pr;patience=0
            tmp=bestfile.with_suffix(".partial.pt")
            torch.save({"job_id":jid,"model":model.state_dict(),"mean":mean,"std":std,
                        "feature_order":SEQ_FEATURES,"epoch":epoch,"fold":fold,"settings":settings},tmp)
            os.replace(tmp,bestfile)
        else:patience+=1
        state={"job_id":jid,"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
               "rng_cpu":torch.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state() if device.type=="cuda" else None,
               "best_pr_auc":best,"patience":patience,"history":history}
        tmp=statefile.with_suffix(".partial.pt");torch.save(state,tmp);os.replace(tmp,statefile)
        atomic_csv(pd.DataFrame(history),exp/f"tables/{jid}_loss.csv")
        if patience>=3:break
    best_state=torch.load(bestfile,map_location=device,weights_only=False);model.load_state_dict(best_state["model"])
    def prediction_frame(ids):
        frame=index.loc[ids,["ticker","trading_date","prediction_time_et","label_value",
                             "proactive_early_warning_eligible"]].copy().reset_index(drop=True)
        frame=frame.rename(columns={"label_value":"label"})
        frame["probability"]=predict(ids)
        frame["first_hit_offset_minutes"]=index.loc[ids,"first_hit_offset_minutes"].to_numpy()
        return frame
    calibration=prediction_frame(cal)
    candidates=np.unique(np.quantile(calibration.probability,np.linspace(.5,1,101)))
    # An earlier calibration period alone determines the operating threshold.
    feasible=[]
    for t in candidates:
        metric=_warning_metrics(calibration,float(t))
        if metric["false_alarm_ticker_day_rate"]<=.05:feasible.append(metric)
    chosen=max(feasible,key=lambda x:(x["event_detection_rate"],-x["false_alarm_ticker_day_rate"])) if feasible else _warning_metrics(calibration,1.0)
    evaluation=prediction_frame(val)
    measured=_warning_metrics(evaluation,chosen["threshold"])
    atomic_csv(evaluation,exp/f"predictions/{jid}.csv.gz",compression="gzip")
    result={"job_id":jid,"model":kind,"minutes":length,"fold":fold,"device":str(device),
            "fit_rows":len(fit),"fit_positive":int(pos),"calibration_rows":len(cal),"evaluation_rows":len(val),
            "fit_dates":old_metrics["fit_dates"],"calibration_dates":old_metrics["calibration_dates"],
            "evaluation_dates":old_metrics["validation_dates"],"embargo_days":old_metrics["embargo_days"],
            "normalization":"fit rows only, observed bars only", "threshold_source":"earlier calibration only",
            "threshold":chosen["threshold"],"calibration_metrics":chosen,"evaluation_metrics":measured,
            "best_epoch":best_state["epoch"],"best_calibration_pr_auc":best,"epochs_completed":len(history),
            "test_used":False,"usable_rule":"current bar present and >=80% lookback observed (min 5)"}
    atomic_json(exp/f"tables/{jid}_metrics.json",result)
    return {"validated":len(evaluation)>0 and bestfile.is_file(),"fold":fold,"pr_auc":measured["pr_auc"],
            "event_detection_rate":measured["event_detection_rate"],"false_alarm_rate":measured["false_alarm_ticker_day_rate"]}
