"""Matched precursor analysis and preparation of local training matrices."""

from __future__ import annotations

import argparse

import hashlib

import json

import importlib.util

import os

import platform

import signal

import socket

import subprocess

import sys

import time

import uuid

import gzip

import math

import threading

from importlib import metadata as importlib_metadata

from datetime import datetime, timezone

from pathlib import Path

from typing import Any

ROOT = Path(__file__).resolve().parents[1]

_HASH_CACHE: dict[tuple[str, int, int], str] = {}

def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def atomic_replace(source: Path, destination: Path, attempts: int = 12) -> None:
    """Retry transient Windows sharing violations from OneDrive/AV scanners."""
    last_error = None
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(min(0.05 * (attempt + 1), 0.5))
    if last_error:
        raise last_error

def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    atomic_replace(tmp, path)

def sha256(path: Path) -> str:
    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if cache_key in _HASH_CACHE:
        return _HASH_CACHE[cache_key]
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    digest = h.hexdigest()
    _HASH_CACHE[cache_key] = digest
    return digest

def _bh_adjust(values):
    import numpy as np
    vals = np.asarray(values, dtype=float)
    out = np.full(vals.shape, np.nan)
    good = np.where(np.isfinite(vals))[0]
    if not len(good): return out
    order = good[np.argsort(vals[good])]
    ranked = vals[order] * len(order) / np.arange(1, len(order)+1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.minimum(ranked, 1.0)
    return out

def stage4_matched_precursor_by_type(job: dict) -> dict:
    """Re-stratify the prior matched precursor sample without touching test dates."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    sample_path, type_path, audit_path = [ROOT / x["path"] for x in job["inputs"]]
    source_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if int(source_audit.get("test_rows_loaded_into_analysis", 0)) != 0:
        return {"validated": False, "reason": "source precursor audit reports test rows"}
    dims = ["first_cross_session", "surge_band_final", "speed_group_train_quartile", "regular_gap_class"]
    types = pd.read_csv(type_path, usecols=["ticker", "trading_date", *dims], keep_default_na=False)
    samples = pd.read_csv(sample_path, compression="gzip", keep_default_na=False)
    if not set(samples["dataset_split"].unique()).issubset({"train", "validation"}):
        return {"validated": False, "reason": "unexpected split in matched sample cache"}
    samples["_event_key"] = samples["ticker"].astype(str) + "|" + samples["trading_date"].astype(str)
    types["_event_key"] = types["ticker"].astype(str) + "|" + types["trading_date"].astype(str)
    enriched = samples.merge(types[["_event_key", *dims]], on="_event_key", how="left", validate="many_to_one")
    matched_rows = len(enriched)
    features_by_lead = {lead: [c for c in samples.columns if c.endswith(f"_delta_{lead}m")] for lead in (5, 10, 20)}
    rows = []
    pairing_audit = {}
    for split in ("train", "validation"):
        for lead in (5, 10, 20):
            part = enriched[(enriched["dataset_split"] == split) & (pd.to_numeric(enriched["lead_minutes"], errors="coerce") == lead)].copy()
            case = part[part["case"].astype(str).str.lower().isin(["true", "1"])].set_index("match_pair_id")
            control = part[part["case"].astype(str).str.lower().isin(["false", "0"])].set_index("match_pair_id")
            pair_ids = case.index.intersection(control.index)
            case = case.loc[pair_ids]; control = control.loc[pair_ids]
            if case.index.has_duplicates or control.index.has_duplicates:
                return {"validated": False, "reason": f"duplicate match pair at {split}/{lead}"}
            pairing_audit[f"{split}_{lead}m"] = {"pair_ids": len(pair_ids), "case_rows": len(case), "control_rows": len(control)}
            if not len(pair_ids): continue
            p = pd.DataFrame({"match_pair_id": pair_ids.astype(str),
                "dataset_split": split, "lead_minutes": lead,
                "segment": case.loc[pair_ids, "segment"].astype(str).to_numpy(),
                "case_ticker": case.loc[pair_ids, "ticker"].astype(str).to_numpy(),
                "case_trading_date": case.loc[pair_ids, "trading_date"].astype(str).to_numpy()})
            p["case_event_key"] = p["case_ticker"] + "|" + p["case_trading_date"]
            for dim in dims:
                p[dim] = case.loc[pair_ids, dim].astype(str).to_numpy()
            for feature in features_by_lead[lead]:
                a = pd.to_numeric(case.loc[pair_ids, feature], errors="coerce").to_numpy()
                b = pd.to_numeric(control.loc[pair_ids, feature], errors="coerce").to_numpy()
                p[feature.removesuffix(f"_delta_{lead}m")] = a-b
            for dim in dims:
                for (segment, group), gp in p.groupby(["segment", dim], dropna=False, sort=False):
                    event_means = gp.groupby("case_event_key", sort=False)[[f.removesuffix(f"_delta_{lead}m") for f in features_by_lead[lead]]].mean()
                    n_events = len(event_means)
                    for feature in event_means.columns:
                        vals = event_means[feature].dropna().to_numpy(dtype=float)
                        n = len(vals)
                        if n == 0: continue
                        mean = float(vals.mean()); sd = float(vals.std(ddof=1)) if n > 1 else np.nan
                        se = sd/math.sqrt(n) if n > 1 and np.isfinite(sd) else np.nan
                        low, high = (mean-1.96*se, mean+1.96*se) if np.isfinite(se) else (np.nan, np.nan)
                        ttest = stats.ttest_1samp(vals, popmean=0.0, nan_policy="omit") if n >= 2 else None
                        rows.append({"dataset_split": split, "segment": segment, "dimension": dim,
                            "group": str(group) if str(group) else "unavailable", "lead_minutes_before_crash": lead,
                            "feature": feature, "matched_pairs": len(gp), "unique_case_ticker_days": n,
                            "paired_difference_mean_case_minus_control": mean,
                            "paired_difference_median": float(np.median(vals)), "case_event_mean_ci95_low": low,
                            "case_event_mean_ci95_high": high, "standardized_effect": mean/sd if n > 1 and sd else np.nan,
                            "p_value_event_level_one_sample_t": float(ttest.pvalue) if ttest is not None else np.nan,
                            "aggregation_unit": "unique case ticker-day; paired feature change difference"})
    result = pd.DataFrame(rows)
    if result.empty: return {"validated": False, "reason": "no paired group results"}
    result["p_bh_within_split"] = np.nan
    for split, ix in result.groupby("dataset_split").groups.items():
        result.loc[ix, "p_bh_within_split"] = _bh_adjust(result.loc[ix, "p_value_event_level_one_sample_t"])
    out = ROOT / job["outputs"][0]; out.parent.mkdir(parents=True, exist_ok=True)
    tmp=out.with_suffix(".csv.tmp"); result.to_csv(tmp,index=False); atomic_replace(tmp,out)
    # Train-selected, pre-crash (<10%) event-time groups; never use post-hoc path shape.
    plot = result[(result.dataset_split == "train") & (result.segment == "drawdown_lt10")
                  & result.dimension.isin(["first_cross_session", "surge_band_final"])
                  & (result.unique_case_ticker_days >= 30)].copy()
    plot = plot.sort_values(["p_bh_within_split", "unique_case_ticker_days"], ascending=[True, False]).head(16)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 7), dpi=220)
    if len(plot):
        labels = [f"{r.dimension}: {r.group}\n{r.feature}, {r.lead_minutes_before_crash}m" for r in plot.itertuples()]
        y = np.arange(len(plot)); means = plot["paired_difference_mean_case_minus_control"].to_numpy()
        err = np.vstack([means-plot["case_event_mean_ci95_low"].to_numpy(),
                         plot["case_event_mean_ci95_high"].to_numpy()-means])
        ax.errorbar(means, y, xerr=err, fmt="o", color="#245b78", capsize=2)
        ax.axvline(0, color="#555", linewidth=1); ax.set_yticks(y, labels, fontsize=7)
        ax.set_xlabel("Matched case minus control precursor-change mean")
    else:
        ax.text(.5,.5,"No eligible subgroup had 30 matched case ticker-days",ha="center",va="center",transform=ax.transAxes)
    ax.set_title("Train-only candidate precursor differences (drawdown <10%)")
    ax.text(.01,.01,"Exploratory matched associations; 95% CI across unique case ticker-days. Not causal.",transform=ax.transAxes,fontsize=8)
    fig.tight_layout(); figpath=ROOT/job["outputs"][1]; figpath.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(figpath,dpi=300,bbox_inches="tight"); plt.close(fig)
    audit={"job_id":job["job_id"],"source_audit":source_audit,"input_hashes":[sha256(sample_path),sha256(type_path),sha256(audit_path)],
        "input_rows":len(samples),"joined_rows":matched_rows,"joined_events":int(types["_event_key"].nunique()),
        "pairing":pairing_audit,"test_used":False,"group_dimensions":dims,
        "case_control_pairing":"case minus its matched control using prior saved match_pair_id; case ticker-day assigned to surge-type group",
        "event_unit":"unique case ticker-day averaged within group/lead before statistics","p_value_correction":"BH within train and validation tables separately"}
    atomic_json(ROOT/job["outputs"][2],audit)
    return {"validated": matched_rows == len(samples) and len(result)>0 and figpath.stat().st_size>10000,
        "matched_rows":matched_rows,"result_rows":len(result),"test_used":False,"figure_bytes":figpath.stat().st_size}

def stage4_precursor_validation_reproducibility(job: dict) -> dict:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table_path, audit_path = [ROOT / x["path"] for x in job["inputs"]]
    df = pd.read_csv(table_path)
    train = df[(df.dataset_split=="train") & (df.segment=="drawdown_lt10") & (df.unique_case_ticker_days>=30)].copy()
    validation = df[(df.dataset_split=="validation") & (df.segment=="drawdown_lt10")].copy()
    train = train.sort_values(["p_bh_within_split","unique_case_ticker_days"],ascending=[True,False])
    selected = train[train.p_bh_within_split < .10].copy()
    # If train has no multiple-testing-adjusted candidate, preserve a small set
    # as descriptive candidates but mark them unselected by the protocol.
    top = train.head(20).copy()
    selected_keys=set(zip(selected.dimension,selected.group,selected.lead_minutes_before_crash,selected.feature))
    val_lookup=validation.set_index(["dimension","group","lead_minutes_before_crash","feature"])
    records=[]
    for row in top.itertuples():
        key=(row.dimension,row.group,row.lead_minutes_before_crash,row.feature)
        try: v=val_lookup.loc[key]
        except KeyError: v=None
        if isinstance(v,pd.DataFrame): v=v.iloc[0]
        train_eff=float(row.paired_difference_mean_case_minus_control)
        val_eff=float(v.paired_difference_mean_case_minus_control) if v is not None else np.nan
        records.append({"dimension":row.dimension,"group":row.group,"segment":row.segment,
            "lead_minutes_before_crash":row.lead_minutes_before_crash,"feature":row.feature,
            "train_unique_case_ticker_days":int(row.unique_case_ticker_days),
            "train_effect":train_eff,"train_p":float(row.p_value_event_level_one_sample_t),
            "train_p_bh":float(row.p_bh_within_split),"train_selected_q_lt_0_10":key in selected_keys,
            "validation_unique_case_ticker_days":int(v.unique_case_ticker_days) if v is not None else 0,
            "validation_effect":val_eff,"validation_ci95_low":float(v.case_event_mean_ci95_low) if v is not None else np.nan,
            "validation_ci95_high":float(v.case_event_mean_ci95_high) if v is not None else np.nan,
            "same_direction_validation":bool(np.sign(train_eff)==np.sign(val_eff)) if np.isfinite(val_eff) else False,
            "validation_ci_excludes_zero":bool(v.case_event_mean_ci95_low*v.case_event_mean_ci95_high>0) if v is not None and np.isfinite(v.case_event_mean_ci95_low) and np.isfinite(v.case_event_mean_ci95_high) else False,
            "interpretation":"exploratory candidate; validation is a recurrence check, not evidence of causality"})
    outdf=pd.DataFrame(records)
    path=ROOT/job["outputs"][0]; path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".csv.tmp"); outdf.to_csv(tmp,index=False); atomic_replace(tmp,path)
    fig,ax=plt.subplots(figsize=(12,7),dpi=220)
    eligible=outdf[outdf.train_selected_q_lt_0_10 & outdf.validation_effect.notna()].copy()
    plot=eligible.head(16) if len(eligible) else outdf[outdf.validation_effect.notna()].head(12)
    if len(plot):
        y=np.arange(len(plot)); val=plot.validation_effect.to_numpy()
        lo=val-plot.validation_ci95_low.to_numpy(); hi=plot.validation_ci95_high.to_numpy()-val
        ax.errorbar(val,y,xerr=np.vstack([lo,hi]),fmt="o",color="#c04b32",capsize=2)
        ax.set_yticks(y,[f"{r.dimension}: {r.group}; {r.feature} ({r.lead_minutes_before_crash}m)" for r in plot.itertuples()],fontsize=7)
        ax.axvline(0,color="#555",linewidth=1); ax.set_xlabel("Validation matched case-control change difference")
        title="Validation recurrence for train-selected signals" if len(eligible) else "Top train candidates shown descriptively; none passed BH q<0.10"
        ax.set_title(title)
    else:
        ax.text(.5,.5,"No comparable train candidates in validation",ha="center",va="center",transform=ax.transAxes)
    fig.tight_layout(); figpath=ROOT/job["outputs"][1]; figpath.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(figpath,dpi=300,bbox_inches="tight"); plt.close(fig)
    n_selected=int(outdf.train_selected_q_lt_0_10.sum())
    recurring=int((outdf.train_selected_q_lt_0_10 & outdf.same_direction_validation & outdf.validation_ci_excludes_zero).sum())
    report=("# Precursor patterns by surge type\n\n"
        f"Train-selected signals at BH q<0.10: **{n_selected}**. Validation signals with same direction and a 95% event-level CI excluding zero: **{recurring}**.\n\n"
        "Previously constructed matched case-control samples were re-stratified by first-cross session, final surge band, train-calibrated speed group, and regular-session opening-gap group. Cases and controls retain the original matching by month, session, point-in-time surge band, elapsed-time bin, and drawdown band. Statistics average repeated anchors within a case ticker-day before inference. The original test split was not read.\n\n"
        "A signal was selected only when its train BH-adjusted p-value was below 0.10 and at least 30 unique case ticker-days were available. If none pass, the plotted top train candidates are descriptive only. Validation checks direction and uncertainty; exploratory subgroup findings are not causal claims.\n\n"
        "The saved matching source covers only its original -30%/10-minute event definition and 5/10/20-minute anchors. It does not establish precursor behavior for all 25 alternative labels; those would require regenerating anchors per label.\n")
    report_path=ROOT/job["outputs"][2]; report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(report,encoding="utf-8")
    return {"validated": len(outdf)>0 and figpath.stat().st_size>10000 and report_path.stat().st_size>300,
        "train_candidates":len(train),"train_selected_q_lt_010":n_selected,"validation_recurrent_selected":recurring,
        "rows":len(outdf),"test_used":False,"figure_bytes":figpath.stat().st_size}

def stage5_prepare_model_matrix(job: dict) -> dict:
    """Stream matching feature/label rows and persist only valid train labels."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    samples_path, label_path, manifest_path = [ROOT / x["path"] for x in job["inputs"]]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    features = manifest["baseline_features"]
    categorical = ["premarket_or_regular", "surge_band"]
    expected_features = 18
    if len(features) != expected_features:
        return {"validated": False, "reason": f"expected 18 baseline features, got {len(features)}"}
    keys = ["ticker", "trading_date", "prediction_time_et"]
    metadata = ["proactive_early_warning_eligible", "current_drawdown_from_running_high"]
    feat_cols = keys + ["dataset_split"] + features + metadata
    label_cols = keys + ["dataset_split", "label_value", "label_status", "first_hit_offset_minutes"]
    sample_iter = pd.read_csv(samples_path, compression="gzip", usecols=feat_cols,
                              chunksize=100_000, keep_default_na=False)
    label_iter = pd.read_csv(label_path, compression="gzip", usecols=label_cols,
                             chunksize=100_000, keep_default_na=False)
    out_path = ROOT / job["outputs"][0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = out_path.with_name(out_path.name + f".{os.getpid()}.partial")
    writer = None
    rows_read = rows_train = rows_valid = rows_written = 0
    dates = set()
    sample_keys_seen = label_keys_seen = 0
    positive = negative = proactive_positive = proactive_negative = 0
    try:
        for xf, yl in zip(sample_iter, label_iter):
            if len(xf) != len(yl):
                return {"validated": False, "reason": f"row chunk length mismatch {len(xf)} vs {len(yl)}"}
            rows_read += len(xf)
            for k in keys + ["dataset_split"]:
                if not xf[k].astype(str).reset_index(drop=True).equals(yl[k].astype(str).reset_index(drop=True)):
                    return {"validated": False, "reason": f"feature/label row alignment mismatch at {k}"}
            # The source is ordered by date split; stop before validation so no
            # validation/test examples enter this training artifact.
            train_mask = xf["dataset_split"].eq("train")
            if not train_mask.any():
                break
            if not train_mask.all():
                xf = xf.loc[train_mask].copy(); yl = yl.loc[train_mask].copy()
            rows_train += len(xf); sample_keys_seen += len(xf); label_keys_seen += len(yl)
            y = pd.to_numeric(yl["label_value"], errors="coerce")
            valid = y.isin([0, 1])
            if not valid.any():
                continue
            xvalid = xf.loc[valid].copy().reset_index(drop=True)
            yvalid = y.loc[valid].astype("int8").reset_index(drop=True)
            xvalid["label_value"] = yvalid
            xvalid["first_hit_offset_minutes"] = pd.to_numeric(yl.loc[valid, "first_hit_offset_minutes"], errors="coerce").to_numpy()
            xvalid["label_status"] = yl.loc[valid, "label_status"].astype(str).to_numpy()
            for feature in features:
                if feature not in categorical:
                    xvalid[feature] = pd.to_numeric(xvalid[feature], errors="coerce")
            for cat in categorical:
                xvalid[cat] = xvalid[cat].astype(str).replace({"": "__MISSING__"})
            xvalid["proactive_early_warning_eligible"] = pd.to_numeric(xvalid["proactive_early_warning_eligible"], errors="coerce").fillna(0).astype("int8")
            xvalid["current_drawdown_from_running_high"] = pd.to_numeric(xvalid["current_drawdown_from_running_high"], errors="coerce")
            positive += int((yvalid == 1).sum()); negative += int((yvalid == 0).sum())
            early = xvalid["proactive_early_warning_eligible"] == 1
            proactive_positive += int((xvalid.loc[early, "label_value"] == 1).sum())
            proactive_negative += int((xvalid.loc[early, "label_value"] == 0).sum())
            dates.update(xvalid["trading_date"].astype(str).unique().tolist())
            rows_written += len(xvalid)
            table = pa.Table.from_pandas(xvalid, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temp_path, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None: writer.close()
    if writer is None or not temp_path.is_file():
        return {"validated": False, "reason": "no complete labeled training rows written"}
    atomic_replace(temp_path, out_path)
    audit = {"job_id": job["job_id"], "created_at": now(), "input_hashes": [sha256(samples_path), sha256(label_path), sha256(manifest_path)],
        "label": job["settings"].get("label_id"), "rows_read_until_train_boundary": rows_read,
        "train_rows_scanned": rows_train, "valid_labeled_rows": rows_written,
        "positive": positive, "negative": negative, "positive_rate": positive/(positive+negative) if positive+negative else None,
        "proactive_positive": proactive_positive, "proactive_negative": proactive_negative,
        "proactive_positive_rate": proactive_positive/(proactive_positive+proactive_negative) if proactive_positive+proactive_negative else None,
        "train_dates": sorted(dates), "train_date_count": len(dates), "feature_order": features,
        "categorical_features": categorical, "excluded_unresolved_and_risk_set_rows": rows_train-rows_written,
        "validation_or_test_rows_used": False, "row_alignment": "exact row keys validated in lockstep before filtering",
        "feature_policy": "only 18 baseline features; no labels, identifiers, future hit fields, or post-hoc event maxima as inputs"}
    atomic_json(ROOT / job["outputs"][1], audit)
    return {"validated": rows_written > 0 and positive > 0 and negative > 0 and len(dates) > 10,
        "rows": rows_written, "positive": positive, "negative": negative, "dates": len(dates),
        "feature_count": len(features), "validation_or_test_rows_used": False}
