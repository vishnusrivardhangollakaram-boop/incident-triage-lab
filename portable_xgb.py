"""Inference for exported XGBoost numerical trees using NumPy and SciPy only."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax


@dataclass
class BoostedTrees:
    encoder: object
    trees: list
    bias: np.ndarray
    groups: list[int]
    multiclass: bool

    def predict_proba(self, frame):
        encoded = self.encoder.transform(frame)
        # Column-wise reads make dense batches unnecessary for one-hot inputs.
        array = encoded.tocsc() if hasattr(encoded, "tocsc") else encoded
        values = {}
        scores = np.tile(self.bias, (len(frame), 1))
        row = np.arange(len(frame))

        def column(feature):
            if feature not in values:
                data = array[:, feature]
                if hasattr(data, "tocoo"):
                    # XGBoost treats implicit sparse entries as missing.
                    sparse = data.tocoo()
                    filled = np.full(len(frame), np.nan)
                    filled[sparse.row] = sparse.data
                    data = filled
                values[feature] = np.asarray(data).ravel()
            return values[feature]

        for tree, group in zip(self.trees, self.groups):
            left, right, features, conditions, default_left = tree
            nodes = np.zeros(len(frame), dtype=int)
            active = left[nodes] >= 0
            while np.any(active):
                subset = row[active]
                current = nodes[active]
                splits = features[current]
                observed = np.empty(len(subset))
                for feature in np.unique(splits):
                    mask = splits == feature
                    observed[mask] = column(feature)[subset[mask]]
                take_left = np.where(np.isnan(observed), default_left[current],
                                     observed < conditions[current])
                nodes[active] = np.where(take_left, left[current], right[current])
                active = left[nodes] >= 0
            scores[:, group] += conditions[nodes]
        if self.multiclass:
            return softmax(scores, axis=1)
        positive = expit(scores[:, 0])
        return np.column_stack((1 - positive, positive))


def portable_pipeline(pipeline, task):
    booster = pipeline[-1].get_booster()
    learner = json.loads(booster.save_raw(raw_format="json"))["learner"]
    engine = learner["gradient_booster"]["model"]
    keys = ("left_children", "right_children", "split_indices", "split_conditions", "default_left")
    trees = [tuple(np.asarray(tree[key], dtype=np.float32 if key == "split_conditions" else int)
                   for key in keys) for tree in engine["trees"]]
    multiclass = task == "priority"
    raw_bias = learner["learner_model_param"]["base_score"]
    parsed_bias = np.asarray(json.loads(raw_bias), dtype=float).reshape(-1)
    if multiclass:
        bias = np.broadcast_to(parsed_bias, (4,)).copy()
    else:
        bias = np.log(parsed_bias / (1 - parsed_bias))
    return BoostedTrees(pipeline[0], trees, bias, engine["tree_info"], multiclass)
