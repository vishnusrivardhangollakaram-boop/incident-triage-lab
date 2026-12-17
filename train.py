"""Reproduce the UCI experiments and export the two deployment models."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, precision_recall_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from incident_core import (
    CONTACT_TYPES, LEVELS, MISSING, PRIORITIES, PRIORITY_FIELDS, SLA_FIELDS, VERSION, WEEKDAYS,
    log_odds, predict_probabilities, shap_values,
)

SOURCE = "https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip"
SOURCE_SHA256 = "6294e29a311647306bfdfc85783f7df66517c197b9cd49aa5ee36ba9c525d1d6"
SEED = 42
TIME_FORMAT = "%d/%m/%Y %H:%M"
TIME_FIELDS = ("opened_at", "sys_updated_at", "closed_at")


def load_events(path):
    if path is not None:
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=["?"])
    with urllib.request.urlopen(SOURCE, timeout=60) as response:
        from io import BytesIO
        body = response.read()
    if hashlib.sha256(body).hexdigest() != SOURCE_SHA256:
        raise ValueError("The UCI archive checksum changed. Verify the new archive before training.")
    with zipfile.ZipFile(BytesIO(body)) as archive, archive.open("incident_event_log.csv") as source:
        return load_events(source)


def snapshot(events):
    raw_count = len(events)
    event_data = events.drop_duplicates().copy()
    required = set(SLA_FIELDS) - {"opened_hour", "opened_weekday"}
    required.update((*TIME_FIELDS, "number", "incident_state", "sys_mod_count", "priority",
                     "made_sla", "opened_by"))
    missing_columns = sorted(required - set(event_data))
    if missing_columns:
        raise ValueError("Missing source columns: " + ", ".join(missing_columns))
    for field in TIME_FIELDS:
        event_data[field] = pd.to_datetime(event_data[field], format=TIME_FORMAT, errors="raise")
    event_data["sys_mod_count"] = pd.to_numeric(event_data["sys_mod_count"], errors="raise")
    if event_data[["number", *TIME_FIELDS, "sys_mod_count"]].isna().any().any():
        raise ValueError("Missing incident identifiers, timestamps or modification counts.")
    impossible = (event_data["sys_updated_at"] < event_data["opened_at"]) | (
        event_data["closed_at"] < event_data["opened_at"])
    # Keep incident membership and final labels, but exclude impossible feature events.
    ordered = event_data.sort_values(["number", "sys_updated_at", "sys_mod_count"], kind="stable")
    final = ordered.drop_duplicates("number", keep="last").set_index("number")
    first = ordered.loc[~impossible.reindex(ordered.index)].drop_duplicates("number").set_index("number")
    if set(first.index) != set(final.index) or not final["incident_state"].eq("Closed").all():
        raise ValueError("Each incident needs a valid opening snapshot and a final Closed event.")
    if not final["made_sla"].isin(["true", "false"]).all():
        raise ValueError("Invalid final SLA outcome.")
    priority = final["priority"].map({f"{index + 1} - {name}": index
                                     for index, name in enumerate(PRIORITIES)})
    if priority.isna().any():
        raise ValueError("Invalid final priority.")
    lookup = event_data.groupby(["impact", "urgency"], dropna=False)["priority"].nunique()
    audit = {
        "events": raw_count,
        "incidents": len(first),
        "duplicates_removed": raw_count - len(event_data),
        "impossible_feature_events_excluded": int(impossible.sum()),
        "priority_lookup_is_deterministic": bool(lookup.max() == 1),
        "first_state_counts": first["incident_state"].value_counts().to_dict(),
        "priority_changed_rate": float((first["priority"] != final["priority"].reindex(first.index)).mean()),
        "breach_rate": float(final["made_sla"].eq("false").mean()),
        "priority_counts": dict(zip(PRIORITIES, priority.value_counts().reindex(range(4), fill_value=0).tolist())),
    }
    first["opened_hour"] = first["opened_at"].dt.hour.astype(str)
    first["opened_weekday"] = first["opened_at"].dt.day_name()
    features = first[list(SLA_FIELDS) + ["opened_by"]].fillna(MISSING).copy()
    features["opened_at"] = first["opened_at"]
    features["label_at"] = final[["sys_updated_at", "closed_at"]].max(axis=1)
    features["priority"] = priority
    features["sla"] = final["made_sla"].eq("false").astype(int)
    return features.sort_values("opened_at", kind="stable"), audit


CANDIDATES = {
    "Majority": [None],
    "Logistic regression": [0.3, 1.0],
    "Random forest": [8, 15],
    "XGBoost": [3, 5],
}


def fit_model(rows, fields, task, family, setting):
    encoder = ColumnTransformer([
        ("opening", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), list(fields)),
    ], sparse_threshold=1.0)
    if family == "Majority":
        model = DummyClassifier(strategy="most_frequent")
    elif family == "Logistic regression":
        model = LogisticRegression(C=setting, class_weight="balanced", max_iter=600)
    elif family == "Random forest":
        model = RandomForestClassifier(n_estimators=120, max_depth=setting, min_samples_leaf=5,
                                       class_weight="balanced_subsample", max_features="sqrt",
                                       random_state=SEED, n_jobs=2)
    else:
        model = XGBClassifier(n_estimators=120, max_depth=setting, learning_rate=0.08,
                              subsample=0.9, colsample_bytree=0.85, tree_method="hist",
                              random_state=SEED, n_jobs=2)
    model_pipeline = make_pipeline(encoder, model)
    args = {}
    if family == "XGBoost":
        args["xgbclassifier__sample_weight"] = compute_sample_weight("balanced", rows[task])
    model_pipeline.fit(rows, rows[task], **args)
    return model_pipeline


def available_before(rows, cutoff):
    return rows[(rows["opened_at"] < cutoff) & (rows["label_at"] < cutoff)]


def ranked_score(task, y, prob):
    if task == "priority":
        return float(f1_score(y, prob.argmax(axis=1), labels=range(4), average="macro",
                              zero_division=0))
    return float(average_precision_score(y, prob[:, 1]))


def choose_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    if not len(thresholds) or np.unique(y).size != 2:
        raise ValueError("Calibration needs both SLA classes.")
    scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(scores == scores.max())[-1]])


def task_report(task, y, prob, threshold=None):
    labels = list(range(4)) if task == "priority" else [0, 1]
    names = list(PRIORITIES) if task == "priority" else ["Met SLA", "Breached SLA"]
    predicted = prob.argmax(axis=1) if task == "priority" else (prob[:, 1] >= threshold).astype(int)
    report = {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, labels=labels, average="macro", zero_division=0),
        "confusion": confusion_matrix(y, predicted, labels=labels).tolist(),
        "classes": classification_report(y, predicted, labels=labels, target_names=names,
                                         output_dict=True, zero_division=0),
    }
    if task == "sla":
        report.update(average_precision=average_precision_score(y, prob[:, 1]),
                      brier=brier_score_loss(y, prob[:, 1]), threshold=threshold)
    return report


def options_from(rows):
    options = {}
    for field in SLA_FIELDS:
        options[field] = sorted(set(rows[field]) - {MISSING})
    options["contact_type"] = list(CONTACT_TYPES)
    options["opened_weekday"] = list(WEEKDAYS)
    options["opened_hour"] = [str(value) for value in range(24)]
    options["impact"] = list(LEVELS)
    options["urgency"] = list(LEVELS)
    return options


def evaluate(rows, audit, output):
    cut40, cut50, cut60, cut65, holdout = [rows.iloc[int(len(rows) * part)]["opened_at"]
                                           for part in (0.40, 0.50, 0.60, 0.65, 0.80)]
    folds = []
    for start, end in zip((cut40, cut50, cut60), (cut50, cut60, cut65)):
        fit = available_before(rows, start)
        val = rows[(rows["opened_at"] >= start) & (rows["opened_at"] < end)
                   & (rows["label_at"] < cut65)]
        folds.append((fit, val))
    fit = available_before(rows, cut65)
    calibration = rows[(rows["opened_at"] >= cut65) & (rows["opened_at"] < holdout)
                       & (rows["label_at"] < holdout)]
    test = rows[rows["opened_at"] >= holdout]
    early = rows[rows["opened_at"] < holdout]
    results = {
        "version": VERSION, "audit": audit, "training": len(fit), "calibration": len(calibration),
        "holdout": len(test), "opening_train_candidates": len(early),
        "train_breach_prevalence": float(fit["sla"].mean()),
        "test_breach_prevalence": float(test["sla"].mean()),
        "train_end": cut65.isoformat(), "test_start": holdout.isoformat(),
        "test_end": test["opened_at"].max().isoformat(),
        "folds": [{"fit": len(a), "validate": len(b), "validation_start": b["opened_at"].min().isoformat()}
                  for a, b in folds],
    }
    bundle = {"version": VERSION, "options": options_from(fit)}
    for task, variants in {
        "priority": {"ticket fields": PRIORITY_FIELDS, "with opened-by code": PRIORITY_FIELDS + ("opened_by",)},
        "sla": {"ticket fields": PRIORITY_FIELDS, "with impact and urgency": SLA_FIELDS},
    }.items():
        choices = []
        for variant, fields in variants.items():
            for family, settings in CANDIDATES.items():
                if family == "Majority" and variant != "ticket fields":
                    continue
                scores = []
                for setting in settings:
                    scores.append([
                        ranked_score(task, val[task],
                                     predict_probabilities(fit_model(a, fields, task, family, setting), val))
                        for a, val in folds
                    ])
                pick = int(np.argmax(np.mean(scores, axis=1)))
                record = {"family": family, "variant": variant, "setting": settings[pick],
                          "cv": float(np.mean(scores[pick])), "cv_folds": scores[pick]}
                choices.append((record, fields))
                print(task, family, variant, f"{record['cv']:.4f}", flush=True)
        eligible = [(r, f) for r, f in choices if r["family"] != "Majority" and
                    (task != "priority" or "opened_by" not in f)]
        best_score = max(r["cv"] for r, _ in eligible)
        winner, winner_fields = next((r, f) for r, f in eligible if r["cv"] >= best_score - 0.005)
        best_model = None
        for record, fields in choices:
            model = fit_model(fit, fields, task, record["family"], record["setting"])
            calibrator = None
            threshold = None
            raw = predict_probabilities(model, test)
            if task == "sla":
                if record["family"] == "Majority":
                    threshold = 0.5
                else:
                    cal_raw = predict_probabilities(model, calibration)[:, 1]
                    calibrator = LogisticRegression().fit(log_odds(cal_raw), calibration["sla"])
                    cal_prob = predict_probabilities(model, calibration, calibrator)[:, 1]
                    threshold = choose_threshold(calibration["sla"], cal_prob)
                    record["raw_brier"] = float(brier_score_loss(test["sla"], raw[:, 1]))
            probabilities = predict_probabilities(model, test, calibrator)
            record["holdout"] = task_report(task, test[task], probabilities, threshold)
            if record is winner:
                best_model, best_prob, best_calibrator = model, probabilities, calibrator
                if task == "sla":
                    bundle["calibrator"], bundle["threshold"] = calibrator, threshold
        if winner["family"] == "XGBoost":
            # XGBoost wheels are available for Windows and Apple Silicon, but current
            # CPU packages omit some native targets. Export the fitted trees without it.
            from portable_xgb import portable_pipeline
            exported = portable_pipeline(best_model, task)
            np.testing.assert_allclose(exported.predict_proba(test), best_model.predict_proba(test),
                                       rtol=1e-5, atol=1e-6)
            best_model = exported
        background = fit[list(winner_fields)].sample(8, random_state=SEED).reset_index(drop=True)
        global_sample = test.sample(72, random_state=SEED)
        magnitudes = Counter()
        for _, row in global_sample.iterrows():
            target = int(np.argmax(predict_probabilities(best_model, row.to_frame().T)[0])) if task == "priority" else 1
            _, effects = shap_values(best_model, row, background, target, best_calibrator, permutations=16)
            magnitudes.update({key: abs(value) / len(global_sample) for key, value in effects.items()})
        bundle[task] = best_model
        bundle[f"{task}_background"] = background
        results[task] = {
            "selected": {"family": winner["family"], "variant": winner["variant"]},
            "candidates": [record for record, _ in choices],
            "global_shap": dict(magnitudes.most_common()),
            "global_shap_count": len(global_sample),
        }
        if task == "sla":
            selected_prob = best_prob[:, 1]
            month_reports = []
            for month, subset in test.assign(probability=selected_prob).groupby(test["opened_at"].dt.to_period("M")):
                y, scores = subset["sla"], subset["probability"]
                month_reports.append({"month": str(month), "incidents": len(subset),
                                      "prevalence": float(y.mean()),
                                      "average_precision": float(average_precision_score(y, scores))
                                      if y.nunique() == 2 else None})
            results[task]["by_month"] = month_reports
            results[task]["by_priority"] = [
                {"priority": name, "incidents": int(mask.sum()), "prevalence": float(test.loc[mask, "sla"].mean()),
                 "alert_rate": float((selected_prob[mask.to_numpy()] >= bundle["threshold"]).mean()),
                 "average_precision": float(average_precision_score(test.loc[mask, "sla"], selected_prob[mask.to_numpy()]))
                 if test.loc[mask, "sla"].nunique() == 2 else None}
                for i, name in enumerate(PRIORITIES) if (mask := test["priority"].eq(i)).any()
            ]
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output / "incident_models.joblib", compress=3)
    (output / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use the official raw CSV already downloaded.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    evaluate(*snapshot(load_events(args.csv)), args.output)


if __name__ == "__main__":
    main()
