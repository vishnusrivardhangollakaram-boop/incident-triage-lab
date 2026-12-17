"""Shared model, input validation, explanations and output contract."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

VERSION = "1.0.0"
PRIORITIES = ("Critical", "High", "Moderate", "Low")
MISSING = "(Unknown)"
CONTACT_TYPES = ("Phone", "Self service", "Email", "IVR", "Direct opening")
LEVELS = ("1 - High", "2 - Medium", "3 - Low")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
FIELDS = {
    "contact_type": "Contact channel",
    "category": "Category",
    "subcategory": "Subcategory",
    "location": "Location",
    "u_symptom": "Symptom",
    "knowledge": "Knowledge flag",
    "notify": "Notification",
    "opened_hour": "Opening hour",
    "opened_weekday": "Opening weekday",
    "impact": "Impact",
    "urgency": "Urgency",
}
PRIORITY_FIELDS = tuple(FIELDS)[:-2]
SLA_FIELDS = tuple(FIELDS)
DEMO_CASES = {
    "Routine phone ticket": {
        "contact_type": "Phone", "category": "Category 42", "subcategory": "Subcategory 174",
        "location": "Location 204", "u_symptom": "Symptom 491", "knowledge": "false",
        "notify": "Do Not Notify", "opened_hour": 10, "opened_weekday": "Monday",
        "impact": "2 - Medium", "urgency": "2 - Medium",
    },
    "High-impact call": {
        "contact_type": "Phone", "category": "Category 26", "subcategory": "Subcategory 223",
        "location": "Location 143", "u_symptom": "Symptom 534", "knowledge": "false",
        "notify": "Do Not Notify", "opened_hour": 21, "opened_weekday": "Friday",
        "impact": "1 - High", "urgency": "1 - High",
    },
    "Self-service with missing fields": {
        "contact_type": "Self service", "knowledge": "true", "notify": "Do Not Notify",
        "opened_hour": 7, "opened_weekday": "Sunday", "impact": "3 - Low", "urgency": "3 - Low",
    },
}


def resource(name):
    return Path(__file__).with_name(name)


@lru_cache(maxsize=1)
def load_bundle():
    path = resource("incident_models.joblib")
    if not path.is_file():
        raise RuntimeError("The trained model bundle is missing. Use a complete project release.")
    bundle = joblib.load(path)
    if bundle.get("version") != VERSION:
        raise RuntimeError("The trained model bundle does not match this app version.")
    for task in ("priority", "sla"):
        pipeline = bundle[task]
        if isinstance(pipeline, Pipeline) and isinstance(pipeline[-1], RandomForestClassifier):
            # Interactive predictions are small, and packaged macOS apps can stall
            # when joblib starts additional workers inside the frozen process.
            pipeline[-1].n_jobs = 1
    return bundle


@lru_cache(maxsize=1)
def load_metrics():
    return json.loads(resource("evaluation.json").read_text(encoding="utf-8"))


def parse_request(raw, options):
    if not isinstance(raw, dict):
        raise ValueError("Provide a JSON object with opening-time incident fields.")
    unknown = raw.keys() - FIELDS.keys()
    if unknown:
        raise ValueError("Unsupported fields: " + ", ".join(sorted(unknown)))
    parsed = {}
    for field, label in FIELDS.items():
        value = raw.get(field)
        if field == "opened_hour":
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                raise ValueError("Opening hour must be a whole number from 0 to 23.")
            text = str(value).strip()
            if not text.isascii() or not text.isdecimal() or len(text) > 2 or int(text) > 23:
                raise ValueError("Opening hour must be a whole number from 0 to 23.")
            parsed[field] = str(int(text))
            continue
        if value is None or (isinstance(value, str) and value.strip() in ("", "?", MISSING)):
            if field in ("contact_type", "opened_weekday"):
                raise ValueError(f"Select {label.lower()}.")
            parsed[field] = MISSING
            continue
        if field == "knowledge" and isinstance(value, bool):
            value = str(value).lower()
        if not isinstance(value, str) or value.strip() not in options[field]:
            raise ValueError(f"Select a recognized value for {label.lower()}.")
        parsed[field] = value.strip()
    return parsed


def predict_probabilities(model, frame, calibrator=None):
    probabilities = model.predict_proba(frame)
    if calibrator is None:
        return probabilities
    return calibrator.predict_proba(log_odds(probabilities[:, 1]))


def log_odds(probabilities):
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def shap_values(model, row, background, target, calibrator=None, permutations=32):
    """Estimate interventional group Shapley values in probability space.

    Each path replaces complete original fields. Using the same background for all
    permutation paths makes the summed contributions equal the score minus its base.
    """
    features = list(background.columns)
    sample = np.asarray([row[field] for field in features], dtype=object)
    starting_rows = background.to_numpy(dtype=object)
    orders = [np.random.default_rng(42 + index).permutation(len(features))
              for index in range(permutations)]
    paths = np.empty((len(orders), len(features) + 1, *starting_rows.shape), dtype=object)
    for index, order in enumerate(orders):
        values = starting_rows.copy()
        paths[index, 0] = values
        for step, column in enumerate(order, 1):
            values[:, column] = sample[column]
            paths[index, step] = values
    frame = pd.DataFrame(paths.reshape(-1, len(features)), columns=features)
    scores = predict_probabilities(model, frame, calibrator)[:, target]
    scores = scores.reshape(len(orders), len(features) + 1, len(background)).mean(axis=2)
    changes = np.diff(scores, axis=1)
    contributions = np.zeros(len(features))
    for order, change in zip(orders, changes):
        contributions[order] += change / permutations
    return float(scores[0, 0]), dict(zip(features, contributions.tolist()))


def factors(model, row, background, target, calibrator=None):
    base, values = shap_values(model, row, background, target, calibrator)
    ordered = sorted(values, key=lambda field: -abs(values[field]))
    return {
        "baseline_probability": base,
        "factors": [{"field": field, "name": FIELDS[field], "value": row[field],
                     "contribution": values[field]} for field in ordered],
    }


def predict(raw, bundle=None):
    bundle = load_bundle() if bundle is None else bundle
    row = parse_request(raw, bundle["options"])
    priority_model = bundle["priority"]
    sla_model = bundle["sla"]
    calibrator = bundle["calibrator"]
    frame = pd.DataFrame([row])
    priority = predict_probabilities(priority_model, frame)[0]
    target = int(priority.argmax())
    sla = float(predict_probabilities(sla_model, frame, calibrator)[0, 1])
    return {
        "model_version": VERSION,
        "input": row,
        "predicted_priority": PRIORITIES[target],
        "priority_scores": dict(zip(PRIORITIES, priority.tolist())),
        "priority_explanation": factors(priority_model, row, bundle["priority_background"], target),
        "sla_breach_probability": sla,
        "sla_alert_threshold": bundle["threshold"],
        "sla_alert": sla >= bundle["threshold"],
        "sla_explanation": factors(sla_model, row, bundle["sla_background"], 1, calibrator),
    }


def formatted_factor(item):
    contribution = item["contribution"] * 100
    return f"{item['name']} · {item['value']}   {contribution:+.1f} pp"
