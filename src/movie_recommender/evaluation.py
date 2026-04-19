from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_top_k(
    recommendations: dict[int, list[int]],
    test_ratings: pd.DataFrame,
    k: int,
) -> dict[str, float]:
    truth = test_ratings.groupby("user_id")["movie_id"].apply(set).to_dict()
    hits = 0
    total_users = 0
    precisions = []
    recalls = []
    ndcgs = []

    for user_id, positives in truth.items():
        ranked = recommendations.get(user_id, [])[:k]
        if not ranked:
            continue
        total_users += 1
        hit_count = sum(1 for movie_id in ranked if movie_id in positives)
        hits += int(hit_count > 0)
        precisions.append(hit_count / k)
        recalls.append(hit_count / max(len(positives), 1))
        dcg = sum((1.0 / math.log2(idx + 2)) for idx, movie_id in enumerate(ranked) if movie_id in positives)
        ideal = sum((1.0 / math.log2(idx + 2)) for idx in range(min(len(positives), k)))
        ndcgs.append(dcg / ideal if ideal else 0.0)

    if total_users == 0:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "hit_rate_at_k": 0.0, "ndcg_at_k": 0.0}
    return {
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
        "hit_rate_at_k": hits / total_users,
        "ndcg_at_k": float(np.mean(ndcgs)),
    }
