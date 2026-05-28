from __future__ import annotations

from collections import defaultdict

import numpy as np
from surprise import accuracy


def regression_metrics(predictions: list) -> dict[str, float]:
    return {
        "rmse": accuracy.rmse(predictions, verbose=False),
        "mae": accuracy.mae(predictions, verbose=False),
    }


def precision_recall_at_k(
    predictions: list,
    k: int = 10,
    threshold: float = 4.0,
) -> tuple[float, float]:
    by_user = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        by_user[uid].append((est, true_r))

    precisions = []
    recalls = []
    for user_predictions in by_user.values():
        user_predictions.sort(key=lambda x: x[0], reverse=True)
        top_k = user_predictions[:k]

        recommended_relevant = sum((true_r >= threshold) for _, true_r in top_k)
        recommended = len(top_k)
        total_relevant = sum((true_r >= threshold) for _, true_r in user_predictions)

        precisions.append(recommended_relevant / recommended if recommended else 0.0)
        recalls.append(recommended_relevant / total_relevant if total_relevant else 0.0)

    return float(np.mean(precisions)), float(np.mean(recalls))


def hit_rate_at_k(predictions: list, k: int = 10, threshold: float = 4.0) -> float:
    by_user = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        by_user[uid].append((est, true_r))

    hits = 0
    for user_predictions in by_user.values():
        user_predictions.sort(key=lambda x: x[0], reverse=True)
        hits += any(true_r >= threshold for _, true_r in user_predictions[:k])

    return hits / len(by_user) if by_user else 0.0
