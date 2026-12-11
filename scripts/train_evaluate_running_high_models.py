"""Train and evaluate leakage-checked early-warning models from the saved dataset.

This script uses the existing row-level date split and writes every model result
as it finishes, so completed models can be skipped on a later run.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
import math
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed/modeling/realtime_running_high_20241007_20261002_v1"
DATASET = DATA_DIR / "running_high_samples.csv.gz"
SPLIT_FILE = DATA_DIR / "date_split.csv"
MANIFEST = ROOT / "outputs/experiments/realtime_running_high_dataset_20261010/feature_manifest.json"
OUT = ROOT / "outputs/experiments/ml_running_high_20261011_v2"

TARGETS = {
    "main": {
        "label": "crash_main_running_high_10m_30",
        "status": "main_label_status",
        "risk": "main_at_risk",
        "hit": "main_first_hit_bar_timestamp_et",
    },
    "sensitivity": {
        "label": "crash_sensitivity_running_high_5m_20",
        "status": "sensitivity_label_status",
        "risk": "sensitivity_at_risk",
        "hit": "sensitivity_first_hit_bar_timestamp_et",
    },
}
SPLITS = ("train", "validation", "test")
MODEL_VARIANTS = (
    ("dummy_prior", "dummy", False),
    ("logistic", "logistic", False),
    ("logistic_balanced", "logistic", True),
    ("lightgbm", "lightgbm", False),
    ("lightgbm_balanced", "lightgbm", True),
    ("random_forest", "random_forest", False),
    ("random_forest_balanced", "random_forest", True),
)


@dataclass
class SplitData:
    x: np.ndarray
    y: np.ndarray
    ticker: np.ndarray
    trading_date: np.ndarray
    prediction_time: np.ndarray
    drawdown: np.ndarray
    hit_time: np.ndarray
    proactive: np.ndarray
    status: np.ndarray


def open_progress(message: str) -> None:
    print(message, flush=True)


def _empty_parts() -> dict[str, list[np.ndarray]]:
    return defaultdict(list)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temp.replace(path)


def _result_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    if exists:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            old_fields = list(reader.fieldnames or [])
            old_rows = list(reader)
        fieldnames = old_fields + [key for key in row if key not in old_fields]
        if fieldnames != old_fields:
            temp = path.with_suffix(path.suffix + ".tmp")
            with temp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(old_rows)
            temp.replace(path)
        else:
            fieldnames = old_fields
    else:
        fieldnames = list(row)
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _one_hot(values: pd.Series, categories: tuple[str, ...]) -> np.ndarray:
    vals = values.fillna("__MISSING__").astype(str).to_numpy()
    out = np.zeros((len(vals), len(categories)), dtype=np.float32)
    mapping = {value: index for index, value in enumerate(categories)}
    unknown_index = mapping.get("__OTHER__")
    for i, value in enumerate(vals):
        index = mapping.get(value, unknown_index)
        if index is not None:
            out[i, index] = 1.0
    return out


def load_target_data(target_name: str, feature_names: list[str], expected_splits: dict[str, str]) -> tuple[dict[str, SplitData], dict[str, Any]]:
    config = TARGETS[target_name]
    metadata_cols = [
        "ticker", "trading_date", "dataset_split", "prediction_time_et",
        "current_drawdown_from_running_high", "general_early_warning_eligible",
        "proactive_early_warning_eligible", config["label"], config["risk"],
        config["status"], config["hit"], "premarket_or_regular", "surge_band",
    ]
    usecols = list(dict.fromkeys(feature_names + metadata_cols))
    float_features = [x for x in feature_names if x not in {"premarket_or_regular", "surge_band"}]
    categorical_levels = {
        "premarket_or_regular": ("premarket", "regular", "__MISSING__", "__OTHER__"),
        "surge_band": ("below_50pct", "50-100%", "100-200%", "200%+", "__MISSING__", "__OTHER__"),
    }
    encoded_feature_names = float_features + [
        f"premarket_or_regular={x}" for x in categorical_levels["premarket_or_regular"]
    ] + [f"surge_band={x}" for x in categorical_levels["surge_band"]]

    collected = {split: _empty_parts() for split in SPLITS}
    audit = {
        "rows_read": 0,
        "evaluable_rows": 0,
        "unlabeled_rows": 0,
        "risk_set_excluded_or_unknown_rows": 0,
        "split_mismatch_rows": 0,
        "unmapped_dates": 0,
        "positive": defaultdict(int),
        "negative": defaultdict(int),
        "proactive_positive": defaultdict(int),
        "proactive_negative": defaultdict(int),
        "event_days": defaultdict(set),
        "feature_missing": defaultdict(lambda: defaultdict(int)),
    }
    chunksize = 180_000
    open_progress(f"[{target_name}] gzip dataset streaming; target={config['label']}")
    for chunk in pd.read_csv(DATASET, usecols=usecols, chunksize=chunksize, low_memory=False):
        audit["rows_read"] += len(chunk)
        authoritative_split = chunk["trading_date"].map(expected_splits)
        audit["unmapped_dates"] += int(authoritative_split.isna().sum())
        audit["split_mismatch_rows"] += int((authoritative_split.notna() & (authoritative_split != chunk["dataset_split"])).sum())
        valid = chunk[config["label"]].isin([0, 1]) & (chunk[config["risk"]] == 1)
        audit["unlabeled_rows"] += int(chunk[config["label"]].isna().sum())
        audit["risk_set_excluded_or_unknown_rows"] += int((~valid).sum())
        if not valid.any():
            continue
        data = chunk.loc[valid].copy()
        split_values = authoritative_split.loc[valid]
        numeric_parts = []
        for feature in float_features:
            numeric_parts.append(pd.to_numeric(data[feature], errors="coerce").to_numpy(dtype=np.float32))
        numeric = np.column_stack(numeric_parts).astype(np.float32, copy=False)
        categories = np.column_stack(
            [
                _one_hot(data["premarket_or_regular"], categorical_levels["premarket_or_regular"]),
                _one_hot(data["surge_band"], categorical_levels["surge_band"]),
            ]
        ).astype(np.float32, copy=False)
        x = np.column_stack([numeric, categories]).astype(np.float32, copy=False)
        y = data[config["label"]].to_numpy(dtype=np.int8)
        proactive = (pd.to_numeric(data["proactive_early_warning_eligible"], errors="coerce").fillna(0).to_numpy() == 1)
        missing_masks = {}
        for feature in feature_names:
            if feature in categorical_levels:
                values = data[feature]
                missing_masks[feature] = (values.isna() | values.astype(str).str.strip().isin({"", "nan", "None"})).to_numpy()
            else:
                missing_masks[feature] = pd.to_numeric(data[feature], errors="coerce").isna().to_numpy()
        for split in SPLITS:
            mask = (split_values.to_numpy() == split)
            if not mask.any():
                continue
            p = collected[split]
            for feature, missing_mask in missing_masks.items():
                audit["feature_missing"][split][feature] += int(missing_mask[mask].sum())
            p["x"].append(x[mask])
            p["y"].append(y[mask])
            p["ticker"].append(data.loc[mask, "ticker"].astype(str).to_numpy())
            p["trading_date"].append(data.loc[mask, "trading_date"].astype(str).to_numpy())
            p["prediction_time"].append(data.loc[mask, "prediction_time_et"].astype(str).to_numpy())
            p["drawdown"].append(pd.to_numeric(data.loc[mask, "current_drawdown_from_running_high"], errors="coerce").to_numpy(dtype=np.float32))
            p["hit_time"].append(data.loc[mask, config["hit"]].fillna("").astype(str).to_numpy())
            p["proactive"].append(proactive[mask].astype(np.uint8))
            p["status"].append(data.loc[mask, config["status"]].fillna("").astype(str).to_numpy())
            y_part = y[mask]
            pro_part = proactive[mask]
            audit["positive"][split] += int((y_part == 1).sum())
            audit["negative"][split] += int((y_part == 0).sum())
            audit["proactive_positive"][split] += int(((y_part == 1) & pro_part).sum())
            audit["proactive_negative"][split] += int(((y_part == 0) & pro_part).sum())
            audit["event_days"][split].update(
                zip(data.loc[mask, "ticker"].astype(str), data.loc[mask, "trading_date"].astype(str))
            )
            audit["evaluable_rows"] += int(mask.sum())
    output = {}
    for split, parts in collected.items():
        output[split] = SplitData(
            x=np.concatenate(parts["x"], axis=0), y=np.concatenate(parts["y"]),
            ticker=np.concatenate(parts["ticker"]), trading_date=np.concatenate(parts["trading_date"]),
            prediction_time=np.concatenate(parts["prediction_time"]), drawdown=np.concatenate(parts["drawdown"]),
            hit_time=np.concatenate(parts["hit_time"]), proactive=np.concatenate(parts["proactive"]),
            status=np.concatenate(parts["status"]),
        )
    audit = {**audit, "positive": dict(audit["positive"]), "negative": dict(audit["negative"]),
             "proactive_positive": dict(audit["proactive_positive"]), "proactive_negative": dict(audit["proactive_negative"]),
             "event_days": {k: len(v) for k, v in audit["event_days"].items()},
             "feature_missing": {split: dict(values) for split, values in audit["feature_missing"].items()},
             "feature_missing_rate": {
                 split: {feature: count / max(1, audit["positive"][split] + audit["negative"][split])
                         for feature, count in values.items()}
                 for split, values in audit["feature_missing"].items()
             },
             "feature_names_encoded": encoded_feature_names}
    return output, audit


def _probabilities(estimator: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x)[:, 1].astype(np.float32)
    decision = estimator.decision_function(x)
    return (1.0 / (1.0 + np.exp(-decision))).astype(np.float32)


def _threshold_from_validation(y: np.ndarray, scores: np.ndarray, data: SplitData) -> tuple[float, dict[str, float]]:
    # Compare points along the validation PR curve, then prefer fewer false-alarm
    # event-days among thresholds within 95% of the best row-level F1.
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if not len(thresholds):
        return 0.5, {"precision": float(precision[0]), "recall": float(recall[0]), "f1": 0.0, "false_alarm_event_days": 0}
    candidates = np.unique(np.quantile(thresholds, np.linspace(0, 1, min(129, len(thresholds)))))
    group_codes, _ = pd.factorize(pd.MultiIndex.from_arrays([data.ticker, data.trading_date]), sort=False)
    group_count = int(group_codes.max()) + 1
    candidate_rows = []
    for threshold in candidates:
        pred = scores >= threshold
        tp = int(np.count_nonzero(pred & (y == 1)))
        fp = int(np.count_nonzero(pred & (y == 0)))
        fn = int(np.count_nonzero(~pred & (y == 1)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        event_alert = np.zeros(group_count, dtype=bool)
        event_success = np.zeros(group_count, dtype=bool)
        np.logical_or.at(event_alert, group_codes, pred)
        np.logical_or.at(event_success, group_codes, pred & (y == 1))
        false_alarm_events = int(np.count_nonzero(event_alert & ~event_success))
        candidate_rows.append((float(threshold), p, r, f, false_alarm_events))
    max_f1 = max(row[3] for row in candidate_rows)
    near_best = [row for row in candidate_rows if row[3] >= max_f1 * 0.95]
    selected = min(near_best, key=lambda row: (row[4], -row[3], -row[0]))
    return selected[0], {"precision": selected[1], "recall": selected[2], "f1": selected[3], "false_alarm_event_days": selected[4]}


def _metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "positive": int(y.sum()), "positive_rate": float(y.mean()) if len(y) else math.nan,
        "pr_auc": float(average_precision_score(y, scores)) if len(y) and y.sum() else math.nan,
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else math.nan,
        "accuracy": float(accuracy_score(y, predicted)) if len(y) else math.nan,
        "precision": float(precision_score(y, predicted, zero_division=0)) if len(y) else math.nan,
        "recall": float(recall_score(y, predicted, zero_division=0)) if len(y) else math.nan,
        "f1": float(f1_score(y, predicted, zero_division=0)) if len(y) else math.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _event_summary(data: SplitData, y: np.ndarray, scores: np.ndarray, threshold: float, target_name: str, cohort: str) -> tuple[dict[str, Any], pd.DataFrame]:
    eligible = np.ones(len(y), dtype=bool) if cohort == "general" else data.proactive.astype(bool)
    idx = np.flatnonzero(eligible)
    if not len(idx):
        return {"event_days": 0}, pd.DataFrame()
    frame = pd.DataFrame({
        "ticker": data.ticker[idx], "trading_date": data.trading_date[idx],
        "prediction_time_et": data.prediction_time[idx], "y": y[idx], "score": scores[idx],
        "drawdown": data.drawdown[idx], "hit_time": data.hit_time[idx],
        "status": data.status[idx],
    })
    frame["alert"] = frame["score"] >= threshold
    frame.sort_values(["ticker", "trading_date", "prediction_time_et"], inplace=True, kind="mergesort")
    groups = frame.groupby(["ticker", "trading_date"], sort=False, observed=True)
    event_records = []
    for (ticker, day), group in groups:
        crash_rows = group.loc[(group.y == 1) & group.hit_time.ne("")]
        crash_time = crash_rows.hit_time.min() if len(crash_rows) else ""
        alerts = group.loc[group.alert]
        first = alerts.iloc[0] if len(alerts) else None
        successful = alerts.loc[alerts.y == 1]
        first_success = successful.iloc[0] if len(successful) else None
        first_warning_is_success = bool(first is not None and first.y == 1 and first.hit_time != "")
        lead = math.nan
        if first_success is not None:
            try:
                warning_ts = pd.Timestamp(first_success.prediction_time_et)
                hit_ts = pd.Timestamp(crash_time)
                lead = (hit_ts - warning_ts).total_seconds() / 60.0
            except (TypeError, ValueError):
                pass
        event_records.append({
            "target": target_name, "cohort": cohort, "ticker": ticker, "trading_date": day,
            "event_positive": int((group.y == 1).any()), "has_warning": int(first is not None),
            "first_warning_time_et": first.prediction_time_et if first is not None else "",
            "first_warning_score": float(first.score) if first is not None else math.nan,
            "first_warning_drawdown": float(first.drawdown) if first is not None else math.nan,
            "first_warning_label": int(first.y) if first is not None else math.nan,
            "first_warning_hit_time_et": first.hit_time if first is not None else "",
            "first_warning_is_success": int(first_warning_is_success),
            "earliest_successful_warning_time_et": first_success.prediction_time_et if first_success is not None else "",
            "actual_first_hit_time_et": crash_time,
            "lead_minutes_lower_bound": lead,
            "warning_drawdown_under_10pct": int(first is not None and float(first.drawdown) < 0.10),
            "warning_rows": int(len(alerts)), "false_horizon_alert_rows": int((alerts.y == 0).sum()),
            "ever_successful_warning": int(len(successful) > 0),
        })
    events = pd.DataFrame.from_records(event_records)
    positive = events.event_positive == 1
    warned = events.has_warning == 1
    detected = events.ever_successful_warning == 1
    event_tp = int(detected.sum())
    event_fp = int((warned & ~detected).sum())
    event_fn = int((positive & ~detected).sum())
    event_tn = int((~positive & ~warned).sum())
    false_warning_events = int((events.false_horizon_alert_rows > 0).sum())
    summary = {
        "event_days": int(len(events)), "positive_event_days": int(positive.sum()),
        "detected_event_days": event_tp,
        "event_detection_rate": float(event_tp / positive.sum()) if positive.any() else math.nan,
        "false_alarm_event_days": event_fp,
        "events_with_any_false_horizon_alert": false_warning_events,
        "event_precision": float(event_tp / (event_tp + event_fp)) if event_tp + event_fp else 0.0,
        "event_recall": float(event_tp / positive.sum()) if positive.any() else math.nan,
        "event_f1": float(2 * event_tp / (2 * event_tp + event_fp + event_fn)) if 2 * event_tp + event_fp + event_fn else 0.0,
        "event_tn": event_tn, "event_fp": event_fp, "event_fn": event_fn, "event_tp": event_tp,
        "median_success_lead_minutes": float(events.loc[events.ever_successful_warning == 1, "lead_minutes_lower_bound"].median()) if detected.any() else math.nan,
        "first_warning_success_events": int(events.first_warning_is_success.sum()),
        "first_warning_success_rate_per_positive_event": float(events.loc[positive, "first_warning_is_success"].mean()) if positive.any() else math.nan,
    }
    return summary, events


def _save_prediction_file(path: Path, data: SplitData, y: np.ndarray, scores: np.ndarray, threshold: float, target: str, model_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "ticker": data.ticker, "trading_date": data.trading_date,
        "prediction_time_et": data.prediction_time, "dataset_split": "test",
        "target": target, "model": model_name, "y_true": y,
        "predicted_probability": scores, "selected_threshold": threshold,
        "current_drawdown_from_running_high": data.drawdown,
        "proactive_early_warning_eligible": data.proactive,
        "first_hit_bar_timestamp_et": data.hit_time, "label_status": data.status,
    })
    frame.to_csv(path, index=False, compression="gzip")


def _plot_pr(path: Path, curves: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for name, (y, scores, baseline) in curves.items():
        precision, recall, _ = precision_recall_curve(y, scores)
        ap = average_precision_score(y, scores) if y.sum() else math.nan
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    if curves:
        ax.axhline(next(iter(curves.values()))[2], color="gray", linestyle="--", linewidth=1, label="positive-rate baseline")
    ax.set(xlabel="Recall", ylabel="Precision", title="Test precision-recall curves")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_confusions(path: Path, matrices: dict[str, tuple[np.ndarray, float]]) -> None:
    if not matrices:
        return
    columns = 2
    rows = math.ceil(len(matrices) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(10, 4.2 * rows), squeeze=False)
    for ax, (name, (cm, _)) in zip(axes.flat, matrices.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_xticks([0, 1], labels=["0", "1"]); ax.set_yticks([0, 1], labels=["0", "1"])
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{value:,}", ha="center", va="center", color="black")
    for ax in axes.flat[len(matrices):]:
        ax.axis("off")
    fig.suptitle("Test confusion matrices at validation-selected thresholds")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _make_estimator(kind: str, weighted: bool, train_y: np.ndarray):
    if kind == "dummy":
        return DummyClassifier(strategy="prior")
    if kind == "logistic":
        clf = LogisticRegression(
            class_weight="balanced" if weighted else None,
            max_iter=500, solver="lbfgs", C=1.0, random_state=41,
        )
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), clf)
    if kind == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise RuntimeError("LightGBM unavailable; install the project modeling extra in a network-enabled environment.") from exc
        return LGBMClassifier(
            objective="binary", n_estimators=400, learning_rate=0.04, num_leaves=31,
            max_depth=-1, subsample=0.85, subsample_freq=1, colsample_bytree=0.9,
            class_weight="balanced" if weighted else None, reg_lambda=1.0,
            n_jobs=4, random_state=41, verbosity=-1,
        )
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=80, max_depth=12, min_samples_leaf=20, max_features="sqrt",
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=2, random_state=41, max_samples=0.8,
        )
    raise ValueError(kind)


def _rebuild_saved_feature_importance(target_out: Path, target_name: str) -> pd.DataFrame:
    rows = []
    for variant, kind, _weighted in MODEL_VARIANTS:
        path = target_out / "models" / f"{variant}.joblib"
        if not path.exists() or kind == "dummy":
            continue
        payload = joblib.load(path)
        estimator = payload["estimator"]
        names = payload["encoded_feature_names"]
        if kind == "logistic":
            classifier = estimator[-1]
            values = classifier.coef_.ravel()
            rows.extend({"target": target_name, "model": variant, "feature": name,
                         "importance": abs(float(value)), "signed_coefficient": float(value)}
                        for name, value in zip(names, values))
        else:
            classifier = estimator
            values = classifier.feature_importances_
            rows.extend({"target": target_name, "model": variant, "feature": name,
                         "importance": float(value), "signed_coefficient": math.nan}
                        for name, value in zip(names, values))
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame.sort_values(["model", "importance"], ascending=[True, False], inplace=True)
        frame.to_csv(target_out / "feature_importance.csv", index=False)
    return frame


def run_target(target_name: str, feature_names: list[str], expected_splits: dict[str, str], args: argparse.Namespace) -> None:
    target_out = OUT / target_name
    (target_out / "predictions").mkdir(parents=True, exist_ok=True)
    (target_out / "models").mkdir(parents=True, exist_ok=True)
    (target_out / "events").mkdir(parents=True, exist_ok=True)
    metrics_path = target_out / "model_metrics.csv"
    result_rows = _result_rows(metrics_path)
    if importlib.util.find_spec("lightgbm"):
        filtered_rows = [
            row for row in result_rows
            if not (row.get("model", "").startswith("lightgbm") and row.get("status") == "blocked_missing_lightgbm")
        ]
        if len(filtered_rows) != len(result_rows):
            with metrics_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(filtered_rows[0]))
                writer.writeheader()
                writer.writerows(filtered_rows)
            result_rows = filtered_rows
    existing = {row["model"] for row in result_rows}
    existing_status = {row["model"]: row.get("status", "") for row in result_rows}
    data, data_audit = load_target_data(target_name, feature_names, expected_splits)
    _write_json(target_out / "data_audit.json", data_audit)
    if data_audit["unmapped_dates"] or data_audit["split_mismatch_rows"]:
        raise ValueError(f"Existing date split validation failed: {data_audit['unmapped_dates']} unmapped, {data_audit['split_mismatch_rows']} mismatches")
    if len(np.unique(data["train"].y)) < 2:
        raise ValueError("Training split must contain both classes")
    open_progress(f"[{target_name}] rows train/val/test: " + "/".join(f"{len(data[s].y):,}" for s in SPLITS))
    curves = {}
    confusions = {}
    importance_rows = []
    proactive_rows = []
    for variant, kind, weighted in MODEL_VARIANTS:
        if args.models and variant not in args.models:
            continue
        prediction_path = target_out / "predictions" / f"test_predictions_{variant}.csv.gz"
        model_path = target_out / "models" / f"{variant}.joblib"
        if existing_status.get(variant) == "blocked_missing_lightgbm":
            open_progress(f"[{target_name}] skip previously recorded unavailable {variant}")
            continue
        if variant in existing and prediction_path.exists() and model_path.exists():
            open_progress(f"[{target_name}] skip completed {variant}")
            existing_prediction = pd.read_csv(prediction_path)
            y_saved = existing_prediction.y_true.to_numpy(dtype=np.int8)
            score_saved = existing_prediction.predicted_probability.to_numpy(dtype=np.float32)
            threshold_saved = float(existing_prediction.selected_threshold.iloc[0])
            saved_metrics = _metrics(y_saved, score_saved, threshold_saved)
            curves[variant] = (y_saved, score_saved, float(y_saved.mean()))
            confusions[variant] = (np.array([[saved_metrics["tn"], saved_metrics["fp"]],
                                             [saved_metrics["fn"], saved_metrics["tp"]]]), threshold_saved)
            proactive_mask = existing_prediction.proactive_early_warning_eligible.to_numpy(dtype=bool)
            if proactive_mask.any():
                saved_data = SplitData(
                    x=np.empty((len(existing_prediction), 0), dtype=np.float32), y=y_saved,
                    ticker=existing_prediction.ticker.astype(str).to_numpy(),
                    trading_date=existing_prediction.trading_date.astype(str).to_numpy(),
                    prediction_time=existing_prediction.prediction_time_et.astype(str).to_numpy(),
                    drawdown=existing_prediction.current_drawdown_from_running_high.to_numpy(dtype=np.float32),
                    hit_time=existing_prediction.first_hit_bar_timestamp_et.fillna("").astype(str).to_numpy(),
                    proactive=proactive_mask.astype(np.uint8), status=existing_prediction.label_status.fillna("").astype(str).to_numpy(),
                )
                pro_metrics = _metrics(y_saved[proactive_mask], score_saved[proactive_mask], threshold_saved)
                pro_events, _ = _event_summary(saved_data, y_saved, score_saved, threshold_saved, target_name, "proactive")
                proactive_rows.append({"target": target_name, "model": variant, "threshold": threshold_saved,
                                       **pro_metrics, **{f"event_{key}": value for key, value in pro_events.items()}})
            continue
        if kind == "lightgbm":
            try:
                import lightgbm  # noqa: F401
            except ImportError:
                _append_csv(metrics_path, {
                    "target": target_name, "model": variant, "status": "blocked_missing_lightgbm",
                    "details": "lightgbm package is unavailable; pip install was blocked by network DNS restriction.",
                })
                existing.add(variant)
                open_progress(f"[{target_name}] LightGBM skipped: dependency unavailable")
                continue
        estimator = _make_estimator(kind, weighted, data["train"].y)
        open_progress(f"[{target_name}] fitting {variant}; n_train={len(data['train'].y):,}")
        started = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(data["train"].x, data["train"].y)
        fit_seconds = time.time() - started
        val_score = _probabilities(estimator, data["validation"].x)
        threshold, val_pr = _threshold_from_validation(data["validation"].y, val_score, data["validation"])
        val_general_event, _ = _event_summary(data["validation"], data["validation"].y, val_score, threshold, target_name, "general")
        test = data["test"]
        test_score = _probabilities(estimator, test.x)
        test_metrics = _metrics(test.y, test_score, threshold)
        test_general_event, event_frame = _event_summary(test, test.y, test_score, threshold, target_name, "general")
        pro_idx = test.proactive.astype(bool)
        proactive_metrics = _metrics(test.y[pro_idx], test_score[pro_idx], threshold) if pro_idx.any() else {}
        test_pro_event, proactive_events = _event_summary(test, test.y, test_score, threshold, target_name, "proactive")
        model_row = {
            "target": target_name, "model": variant, "status": "completed", "class_weighted": weighted,
            "threshold_selection": "validation PR thresholds: minimize event false alarms among candidates within 95% of max sample F1",
            "selected_threshold": threshold, "validation_precision_at_selected_threshold": val_pr["precision"],
            "validation_recall_at_selected_threshold": val_pr["recall"], "validation_f1_at_selected_threshold": val_pr["f1"],
            "validation_false_alarm_event_days": val_general_event.get("false_alarm_event_days", 0),
            "validation_event_detection_rate": val_general_event.get("event_detection_rate", math.nan),
            "fit_seconds": fit_seconds,
            **{f"test_{k}": v for k, v in test_metrics.items()},
            "test_pr_auc_positive_rate_baseline": test_metrics.get("positive_rate"),
            **{f"test_general_{k}": v for k, v in test_general_event.items()},
            **{f"test_proactive_{k}": v for k, v in proactive_metrics.items()},
            **{f"test_proactive_event_{k}": v for k, v in test_pro_event.items()},
        }
        _append_csv(metrics_path, model_row)
        _save_prediction_file(prediction_path, test, test.y, test_score, threshold, target_name, variant)
        event_frame.to_csv(target_out / "events" / f"test_event_warnings_{variant}.csv", index=False)
        proactive_events.to_csv(target_out / "events" / f"test_proactive_event_warnings_{variant}.csv", index=False)
        model_payload = {"estimator": estimator, "feature_names": feature_names, "encoded_feature_names": data_audit["feature_names_encoded"],
                         "target": target_name, "model": variant, "threshold": threshold, "threshold_rule": model_row["threshold_selection"]}
        joblib.dump(model_payload, model_path, compress=3)
        if kind == "logistic":
            clf = estimator[-1]
            raw = clf.coef_.ravel()
            for name, coef in zip(data_audit["feature_names_encoded"], raw):
                importance_rows.append({"target": target_name, "model": variant, "feature": name, "importance": abs(float(coef)), "signed_coefficient": float(coef)})
        elif kind == "random_forest":
            for name, importance in zip(data_audit["feature_names_encoded"], estimator.feature_importances_):
                importance_rows.append({"target": target_name, "model": variant, "feature": name, "importance": float(importance), "signed_coefficient": math.nan})
        elif kind == "lightgbm":
            for name, importance in zip(data_audit["feature_names_encoded"], estimator.feature_importances_):
                importance_rows.append({"target": target_name, "model": variant, "feature": name, "importance": float(importance), "signed_coefficient": math.nan})
        curves[variant] = (test.y, test_score, test_metrics["positive_rate"])
        confusions[variant] = (np.array([[test_metrics["tn"], test_metrics["fp"]], [test_metrics["fn"], test_metrics["tp"]]]), threshold)
        proactive_rows.append({"target": target_name, "model": variant, "threshold": threshold, **proactive_metrics, **{f"event_{k}": v for k, v in test_pro_event.items()}})
        existing.add(variant)
        del estimator, val_score, test_score
        gc.collect()
        open_progress(f"[{target_name}] saved {variant} (fit {fit_seconds:.1f}s; validation threshold {threshold:.5g})")
    if curves:
        _plot_pr(target_out / "test_pr_curves.png", curves)
    if confusions:
        _plot_confusions(target_out / "test_confusion_matrices.png", confusions)
    importance = _rebuild_saved_feature_importance(target_out, target_name)
    if not importance.empty:
        fig, ax = plt.subplots(figsize=(10, 8))
        # Keep tree importances together; standardized logistic coefficients are
        # on a different scale and should not be averaged into this plot.
        chosen = importance.loc[importance.model.str.contains("random_forest|lightgbm", regex=True)].copy()
        if chosen.empty:
            chosen = importance
        chosen = chosen.groupby("feature", as_index=False).importance.mean().nlargest(18, "importance").sort_values("importance")
        ax.barh(chosen.feature, chosen.importance, color="#337ab7")
        ax.set_title(f"{target_name}: mean tree feature importance")
        fig.tight_layout(); fig.savefig(target_out / "feature_importance_top.png", dpi=150); plt.close(fig)
    if proactive_rows:
        pd.DataFrame(proactive_rows).to_csv(target_out / "proactive_metrics.csv", index=False)
    del data
    gc.collect()


def validate_inputs() -> tuple[list[str], dict[str, str], dict[str, Any]]:
    for path in (DATASET, SPLIT_FILE, MANIFEST):
        if not path.exists():
            raise FileNotFoundError(path)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    features = manifest["features"]
    forbidden = {
        "ticker", "trading_date", "dataset_split", "bar_timestamp_et", "prediction_time_et",
        "first_50pct_crossing_bar_timestamp_et", "minutes_since_first_50pct_cross", "running_high_price",
        "crash_main_running_high_10m_30", "crash_sensitivity_running_high_5m_20", "main_first_hit_bar_timestamp_et",
        "sensitivity_first_hit_bar_timestamp_et", "general_early_warning_eligible", "proactive_early_warning_eligible",
        "main_at_risk", "sensitivity_at_risk", "main_label_status", "sensitivity_label_status",
        "main_observed_minutes", "main_expected_minutes", "sensitivity_observed_minutes", "sensitivity_expected_minutes",
        "main_first_hit_offset_minutes", "sensitivity_first_hit_offset_minutes",
        "legacy_crash_main_peak_based", "legacy_crash_sensitivity_peak_based", "security_type",
    }
    if forbidden.intersection(features):
        raise ValueError(f"Forbidden columns in feature manifest: {sorted(forbidden.intersection(features))}")
    expected = pd.read_csv(SPLIT_FILE, dtype={"trading_date": str})
    if expected.trading_date.duplicated().any():
        raise ValueError("date_split.csv contains duplicate dates")
    if not set(expected.dataset_split if "dataset_split" in expected else expected["dataset_split"]).issubset(set(SPLITS)):
        raise ValueError("Unexpected date split value")
    mapping = dict(zip(expected.trading_date, expected.dataset_split))
    groups_by_date = {day: split for day, split in mapping.items()}
    group_counts = {split: int((expected.dataset_split == split).sum()) for split in SPLITS}
    stat = DATASET.stat()
    signature = hashlib.sha256()
    with DATASET.open("rb") as stream:
        signature.update(stream.read(1024 * 1024))
        stream.seek(max(0, stat.st_size - 1024 * 1024))
        signature.update(stream.read(1024 * 1024))
    try:
        lightgbm_version = version("lightgbm")
    except PackageNotFoundError:
        lightgbm_version = None
    audit = {
        "dataset": str(DATASET), "dataset_bytes": stat.st_size, "dataset_sha256_first_last_1mb": signature.hexdigest(),
        "split_days": group_counts, "features": features, "categorical_features": manifest.get("categorical_features", []),
        "forbidden_feature_intersection": [], "label_derived_fields_excluded": True,
        "split_source": str(SPLIT_FILE), "feature_manifest": str(MANIFEST),
        "modeling_extra_declared": "scikit-learn>=1.5,<2; lightgbm>=4,<5",
        "runtime": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__,
                    "pandas": pd.__version__, "numpy": np.__version__, "lightgbm": lightgbm_version},
    }
    return features, groups_by_date, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=["main", "sensitivity"])
    parser.add_argument("--models", nargs="+", choices=[x[0] for x in MODEL_VARIANTS], help="Run selected model variants")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    features, expected_splits, audit = validate_inputs()
    _write_json(OUT / "run_manifest.json", audit)
    open_progress(f"Input checks passed; features={len(features)}; split days={audit['split_days']}; output={OUT}")
    for target_name in args.targets:
        run_target(target_name, features, expected_splits, args)
    open_progress("Model run finished. See per-target model_metrics.csv and data_audit.json.")


if __name__ == "__main__":
    main()
