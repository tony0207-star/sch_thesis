"""Train/validate early-warning feature/model candidates; test only the final pick."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

import build_online_features as feature_builder
import train_evaluate_running_high_models as prior

ROOT = Path(__file__).resolve().parents[1]
DATA = feature_builder.OUT / "enhanced_main_samples.csv.gz"
OUT = ROOT / "outputs/experiments/early_warning_improvement_20261011"
MAIN_LABEL = "crash_main_running_high_10m_30"
RANDOM_STATE = 41


class ModelData:
    def __init__(self, x, y, ticker, day, time_et, drawdown, hit, proactive, status):
        self.x, self.y, self.ticker, self.trading_date = x, y, ticker, day
        self.prediction_time, self.drawdown, self.hit_time = time_et, drawdown, hit
        self.proactive, self.status = proactive, status

    def subset(self, mask):
        return ModelData(self.x[mask], self.y[mask], self.ticker[mask], self.trading_date[mask],
                         self.prediction_time[mask], self.drawdown[mask], self.hit_time[mask],
                         self.proactive[mask], self.status[mask])


def encode_frame(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, list[str]]:
    categorical = ["premarket_or_regular", "surge_band"]
    numeric = [name for name in features if name not in categorical]
    parts = [df[numeric].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)]
    names = numeric.copy()
    levels = {
        "premarket_or_regular": ("premarket", "regular", "__MISSING__", "__OTHER__"),
        "surge_band": ("below_50pct", "50-100%", "100-200%", "200%+", "__MISSING__", "__OTHER__"),
    }
    for col in categorical:
        parts.append(prior._one_hot(df[col], levels[col]))
        names.extend(f"{col}={value}" for value in levels[col])
    return np.column_stack(parts).astype(np.float32, copy=False), names


def load_data() -> tuple[dict[str, ModelData], list[str], dict]:
    manifest = json.loads((feature_builder.OUT / "feature_manifest.json").read_text(encoding="utf-8"))
    features = manifest["all_features"]
    metadata = ["dataset_split", "ticker", "trading_date", "prediction_time_et", "current_drawdown_from_running_high",
                MAIN_LABEL, "proactive_early_warning_eligible", "main_first_hit_bar_timestamp_et", "main_label_status"]
    df = pd.read_csv(DATA, usecols=list(dict.fromkeys(features + metadata)), low_memory=False)
    df[MAIN_LABEL] = pd.to_numeric(df[MAIN_LABEL], errors="coerce")
    df = df[df[MAIN_LABEL].isin([0, 1])].copy()
    split_counts = df.groupby("dataset_split").size().to_dict()
    x, encoded_names = encode_frame(df, features)
    y = df[MAIN_LABEL].to_numpy(dtype=np.int8)
    result = {}
    for split in ("train", "validation", "test"):
        mask = df.dataset_split.to_numpy() == split
        result[split] = ModelData(
            x[mask], y[mask], df.ticker.astype(str).to_numpy()[mask],
            df.trading_date.astype(str).to_numpy()[mask], df.prediction_time_et.astype(str).to_numpy()[mask],
            pd.to_numeric(df.current_drawdown_from_running_high, errors="coerce").to_numpy(dtype=np.float32)[mask],
            df.main_first_hit_bar_timestamp_et.fillna("").astype(str).to_numpy()[mask],
            df.proactive_early_warning_eligible.fillna(0).to_numpy(dtype=np.uint8)[mask].astype(bool),
            df.main_label_status.fillna("").astype(str).to_numpy()[mask],
        )
    # The saved chronological split is authoritative; assert ticker-day integrity.
    group_split_counts = df.groupby(["ticker", "trading_date"]).dataset_split.nunique()
    split_audit = {"rows_by_split": split_counts, "ticker_day_cross_split_violations": int((group_split_counts > 1).sum()),
                   "feature_count": len(features), "encoded_feature_count": len(encoded_names),
                   "proactive_train_rows": int((df.dataset_split.eq("train") & df.proactive_early_warning_eligible.eq(1)).sum()),
                   "proactive_validation_rows": int((df.dataset_split.eq("validation") & df.proactive_early_warning_eligible.eq(1)).sum()),
                   "proactive_test_rows": int((df.dataset_split.eq("test") & df.proactive_early_warning_eligible.eq(1)).sum())}
    return result, encoded_names, split_audit


def make_rf(weighted: bool, depth: int = 12, n_estimators: int = 80):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=depth, min_samples_leaf=20,
                                  max_features="sqrt", class_weight="balanced_subsample" if weighted else None,
                                  n_jobs=2, random_state=RANDOM_STATE, max_samples=.8)


def make_lgbm(weighted: bool, leaves: int = 31):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(objective="binary", n_estimators=400, learning_rate=.04, num_leaves=leaves,
                          max_depth=-1, subsample=.85, subsample_freq=1, colsample_bytree=.9,
                          class_weight="balanced" if weighted else None, reg_lambda=1.0,
                          n_jobs=4, random_state=RANDOM_STATE, verbosity=-1)


def predict(estimator, x):
    return estimator.predict_proba(x)[:, 1].astype(np.float32)


def summarize(data: ModelData, scores: np.ndarray, threshold: float, cohort: str, model: str, feature_set: str) -> dict:
    eligible = data.proactive if cohort == "proactive" else np.ones(len(data.y), dtype=bool)
    idx = np.flatnonzero(eligible)
    y, score = data.y[idx], scores[idx]
    pred = score >= threshold
    keys = list(zip(data.ticker[idx], data.trading_date[idx]))
    work = pd.DataFrame({"key": keys, "y": y, "pred": pred})
    event = work.groupby("key", sort=False).agg(positive=("y", "max"), alert=("pred", "max"))
    successes = work.assign(success=work.pred & (work.y == 1)).groupby("key", sort=False).success.max()
    event["success"] = successes
    event_pos = event.positive.astype(bool)
    detected = event.success.astype(bool)
    fp = event.alert.astype(bool) & ~detected
    n_alert_events = int(event.alert.sum())
    day_keys = work.key
    alert_count = int(pred.sum())
    positive_count = int(y.sum())
    row = {
        "model": model, "feature_set": feature_set, "cohort": cohort,
        "n": len(y), "positive": positive_count, "positive_rate": float(y.mean()) if len(y) else math.nan,
        "pr_auc": float(average_precision_score(y, score)) if positive_count else math.nan,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "threshold": float(threshold), "ticker_days": int(len(event)),
        "positive_ticker_days": int(event_pos.sum()), "detected_positive_ticker_days": int((event_pos & detected).sum()),
        "event_detection_rate": float((event_pos & detected).sum() / event_pos.sum()) if event_pos.sum() else math.nan,
        "false_alarm_ticker_days": int(fp.sum()), "false_alarm_ticker_day_rate": float(fp.sum() / len(event)) if len(event) else math.nan,
        "alert_ticker_days": n_alert_events,
        "repeated_alert_rows_beyond_first": max(0, alert_count - n_alert_events),
    }
    # lead time is evaluated once per ticker-day, using the earliest alert and
    # separately the earliest alert on a positive labeled horizon.
    if cohort == "proactive":
        d = data.subset(eligible)
    else:
        d = data
    pred_rows = pd.DataFrame({"ticker": d.ticker, "day": d.trading_date, "time": d.prediction_time,
                              "hit": d.hit_time, "y": d.y, "score": scores[idx], "alert": pred})
    leads, successful_leads = [], []
    for _, group in pred_rows.groupby(["ticker", "day"], sort=False):
        alerts = group[group.alert].sort_values("time")
        hit_times = group.loc[(group.y == 1) & group.hit.ne(""), "hit"]
        if alerts.empty or hit_times.empty:
            continue
        hit = pd.to_datetime(hit_times, errors="coerce").min()
        first_alert = alerts.iloc[0]
        first_lead = (hit - pd.to_datetime(first_alert.time)).total_seconds() / 60
        if first_lead >= 0:
            leads.append(first_lead)
        successful = alerts[alerts.y == 1]
        if not successful.empty:
            success_lead = (hit - pd.to_datetime(successful.iloc[0].time)).total_seconds() / 60
            if success_lead >= 0:
                successful_leads.append(success_lead)
    row.update({
        "first_alert_lead_median_min": float(np.median(leads)) if leads else math.nan,
        "first_alert_lead_p10_min": float(np.quantile(leads, .1)) if leads else math.nan,
        "first_alert_lead_p90_min": float(np.quantile(leads, .9)) if leads else math.nan,
        "successful_warning_lead_median_min": float(np.median(successful_leads)) if successful_leads else math.nan,
        "successful_warning_events_with_lead": len(successful_leads),
    })
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feature_audit = json.loads((OUT / "feature_build_audit.json").read_text(encoding="utf-8"))
    base_names = feature_builder.BASE_FEATURES
    all_names = feature_builder.FEATURE_FIELDS
    # Feature matrices were built with [all numeric, then categoricals]. Re-encode
    # baseline views from the enriched table to keep names/order fully consistent.
    dfcols = list(dict.fromkeys(all_names + ["dataset_split", "ticker", "trading_date", "prediction_time_et",
             "current_drawdown_from_running_high", MAIN_LABEL, "proactive_early_warning_eligible",
             "main_first_hit_bar_timestamp_et", "main_label_status"]))
    full_df = pd.read_csv(DATA, usecols=dfcols, low_memory=False)
    full_df = full_df[full_df[MAIN_LABEL].isin([0, 1])].copy()
    group_split_counts = full_df.groupby(["ticker", "trading_date"]).dataset_split.nunique()
    split_audit = {"rows_by_split": full_df.groupby("dataset_split").size().to_dict(),
                   "ticker_day_cross_split_violations": int((group_split_counts > 1).sum()),
                   "feature_count": len(all_names),
                   "proactive_train_rows": int((full_df.dataset_split.eq("train") & full_df.proactive_early_warning_eligible.eq(1)).sum()),
                   "proactive_validation_rows": int((full_df.dataset_split.eq("validation") & full_df.proactive_early_warning_eligible.eq(1)).sum()),
                   "proactive_test_rows": int((full_df.dataset_split.eq("test") & full_df.proactive_early_warning_eligible.eq(1)).sum())}
    if split_audit["ticker_day_cross_split_violations"]:
        raise RuntimeError("ticker-day split leakage detected")
    base_x, base_encoded = encode_frame(full_df, base_names)
    all_x, all_encoded = encode_frame(full_df, all_names)
    # Align arrays with split_data ordering (same dataframe load/sort order).
    base_data, all_data = {}, {}
    y_all = pd.to_numeric(full_df[MAIN_LABEL], errors="coerce").to_numpy(dtype=np.int8)
    proactive = full_df.proactive_early_warning_eligible.fillna(0).to_numpy(dtype=np.uint8).astype(bool)
    ticker = full_df.ticker.astype(str).to_numpy(); day = full_df.trading_date.astype(str).to_numpy()
    ptime = full_df.prediction_time_et.astype(str).to_numpy()
    drawdown = pd.to_numeric(full_df.current_drawdown_from_running_high, errors="coerce").to_numpy(dtype=np.float32)
    hit = full_df.main_first_hit_bar_timestamp_et.fillna("").astype(str).to_numpy()
    status = full_df.main_label_status.fillna("").astype(str).to_numpy()
    split = full_df.dataset_split.to_numpy()
    for name, matrix in [("baseline", base_x), ("enhanced", all_x)]:
        target = base_data if name == "baseline" else all_data
        for split_name in ("train", "validation", "test"):
            mask = split == split_name
            target[split_name] = ModelData(matrix[mask], y_all[mask], ticker[mask], day[mask], ptime[mask],
                                          drawdown[mask], hit[mask], proactive[mask], status[mask])
    del full_df, base_x, all_x

    validation_rows = []
    fitted = {}
    selected_thresholds = {}
    candidates = []
    # Exact baseline RF hyperparameters from the prior experiment.
    for weighted in (False, True):
        name = "baseline_rf" + ("_balanced" if weighted else "")
        candidates.append((name, "baseline", "general", "rf", weighted, {"depth": 12, "trees": 80, "tuned": False}))
    # Feature-rich, all-time population models.
    for kind, weights in [("rf", (False, True)), ("lgbm", (False, True))]:
        for weighted in weights:
            configs = ({"depth": 12, "trees": 60},) if kind == "rf" else ({"leaves": 31},)
            for config in configs:
                name = f"general_enhanced_{kind}_{'balanced' if weighted else 'base'}_{config.get('depth', config.get('leaves'))}"
                candidates.append((name, "enhanced", "general", kind, weighted, {**config, "tuned": True}))
    # Dedicated pre-crash cohort models; validation tuning is intentionally small.
    for kind in ("rf", "lgbm"):
        for weighted in (False, True):
            configs = ({"depth": 10, "trees": 60}, {"depth": 14, "trees": 60}) if kind == "rf" else ({"leaves": 15}, {"leaves": 31})
            for config in configs:
                name = f"proactive_only_{kind}_{'balanced' if weighted else 'base'}_{config.get('depth', config.get('leaves'))}"
                candidates.append((name, "enhanced", "proactive", kind, weighted, {**config, "tuned": True}))

    # Model selection and thresholds use train/validation only.
    for number, (name, feature_set, training_cohort, kind, weighted, config) in enumerate(candidates, 1):
        train = (base_data if feature_set == "baseline" else all_data)["train"]
        val = (base_data if feature_set == "baseline" else all_data)["validation"]
        if training_cohort == "proactive":
            train_mask, val_mask = train.proactive, val.proactive
            train_fit, val_eval = train.subset(train_mask), val.subset(val_mask)
        else:
            train_fit, val_eval = train, val
        if kind == "rf":
            estimator = make_rf(weighted, config.get("depth", 12), config.get("trees", 80))
        else:
            estimator = make_lgbm(weighted, config.get("leaves", 31))
        started = time.time()
        estimator.fit(train_fit.x, train_fit.y)
        val_scores = predict(estimator, val_eval.x)
        threshold, threshold_stats = prior._threshold_from_validation(val_eval.y, val_scores, val_eval)
        scope = "proactive" if training_cohort == "proactive" else "general"
        summary = summarize(val_eval, val_scores, threshold, scope, name, feature_set)
        summary.update({"training_cohort": training_cohort, "class_weighted": weighted, "model_kind": kind,
                        "config": json.dumps(config, sort_keys=True), "fit_seconds": time.time() - started,
                        "validation_threshold_f1": threshold_stats["f1"],
                        "validation_threshold_false_alarm_ticker_days": threshold_stats["false_alarm_event_days"]})
        validation_rows.append(summary)
        if training_cohort == "general":
            pro_summary = summarize(val_eval, val_scores, threshold, "proactive", name, feature_set)
            pro_summary.update({"training_cohort": training_cohort, "class_weighted": weighted, "model_kind": kind,
                                "config": json.dumps(config, sort_keys=True), "fit_seconds": time.time() - started,
                                "validation_threshold_f1": threshold_stats["f1"],
                                "validation_threshold_false_alarm_ticker_days": threshold_stats["false_alarm_event_days"]})
            validation_rows.append(pro_summary)
        fitted[name] = (estimator, feature_set, training_cohort, threshold, config)
        selected_thresholds[name] = threshold
        print(f"[{number}/{len(candidates)}] {name}: val PR-AUC={summary['pr_auc']:.4f}, event={summary['event_detection_rate']:.3f}, false/day={summary['false_alarm_ticker_day_rate']:.3f}", flush=True)

    val_table = pd.DataFrame(validation_rows)
    val_path = OUT / "validation_model_comparison.csv"
    val_table.to_csv(val_path, index=False)
    # Use the exact validation proactive false-alarm rate of the baseline RF as a
    # guardrail (+2 percentage points tolerance); maximize detection within it.
    baseline_row = val_table.loc[val_table.model == "baseline_rf"].iloc[0]
    baseline_feature_model, _, _, baseline_threshold, _ = fitted["baseline_rf"]
    baseline_val = base_data["validation"]
    baseline_scores = predict(baseline_feature_model, baseline_val.x)
    baseline_pro = summarize(baseline_val, baseline_scores, baseline_threshold, "proactive", "baseline_rf", "baseline")
    baseline_far = float(baseline_pro["false_alarm_ticker_day_rate"])
    # Compare every model in the same validation proactive cohort. A general-
    # population model is eligible if it also performs well before 10% drawdown.
    pro_candidates = val_table[val_table.cohort == "proactive"].copy()
    max_far = baseline_far + .02
    eligible = pro_candidates[pro_candidates.false_alarm_ticker_day_rate <= max_far]
    if eligible.empty:
        eligible = pro_candidates
        selection_note = "No candidate met baseline proactive FAR + 2pp; selected minimum FAR, then higher event detection and PR-AUC."
        chosen_row = eligible.sort_values(["false_alarm_ticker_day_rate", "event_detection_rate", "pr_auc"], ascending=[True, False, False]).iloc[0]
    else:
        selection_note = "Among all models with validation proactive FAR <= baseline RF FAR + 2pp, selected highest event detection, then PR-AUC, then precision."
        chosen_row = eligible.sort_values(["event_detection_rate", "pr_auc", "precision"], ascending=False).iloc[0]
    selected_name = str(chosen_row.model)
    chosen_estimator, chosen_feature_set, chosen_cohort, chosen_threshold, chosen_config = fitted[selected_name]
    # One final test evaluation for the single validation-selected model.
    test = all_data["test"] if chosen_feature_set == "enhanced" else base_data["test"]
    test_scores = predict(chosen_estimator, test.x)
    test_cohorts = ("general", "proactive") if chosen_cohort == "general" else ("proactive",)
    test_summaries = []
    for test_cohort in test_cohorts:
        test_summary = summarize(test, test_scores, chosen_threshold, test_cohort, selected_name, chosen_feature_set)
        test_summary["test_threshold_fixed_from_validation"] = chosen_threshold
        test_summary["selected_config"] = json.dumps(chosen_config, sort_keys=True)
        test_summaries.append(test_summary)
    pd.DataFrame(test_summaries).to_csv(OUT / "selected_model_test_once.csv", index=False)
    joblib.dump({"estimator": chosen_estimator, "feature_set": chosen_feature_set,
                 "features": base_encoded if chosen_feature_set == "baseline" else all_encoded,
                 "threshold": chosen_threshold, "model": selected_name, "config": chosen_config}, OUT / "selected_proactive_model.joblib")
    report = {
        "label": MAIN_LABEL, "split_policy": "original chronological 70/15/15 date split, 349/75/75 trading dates",
        "baseline_feature_count": len(base_names), "enhanced_feature_count": len(all_names),
        "added_features": feature_builder.NEW_FEATURES, "split_audit": split_audit,
        "feature_build_audit": feature_audit, "validation_baseline_proactive_rf_far": baseline_far,
        "selection_far_ceiling": max_far, "selected_model": selected_name,
        "selected_threshold_from_validation": chosen_threshold, "selection_rule": selection_note,
        "validation_candidates": len(validation_rows), "test_evaluations": 1,
        "test_caveat": "The legacy test set was repeatedly inspected before this experiment; the new selected-model test score is therefore not a pristine one-time confirmatory estimate.",
        "test_metrics": test_summaries,
        "no_external_api_requests": True,
    }
    (OUT / "model_selection_and_test_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Selected on validation: {selected_name} threshold={chosen_threshold:.6f}", flush=True)
    print(pd.DataFrame([test_summary]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
