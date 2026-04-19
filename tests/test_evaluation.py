from __future__ import annotations

import numpy as np
import pandas as pd

from movie_recommender.evaluation import evaluate_top_k, rmse


def test_rmse_returns_expected_value() -> None:
    actual = pd.Series([3.0, 4.0])
    predicted = np.array([2.0, 5.0])

    assert rmse(actual, predicted) == 1.0


def test_evaluate_top_k_computes_ranking_metrics() -> None:
    recommendations = {1: [10, 20, 30], 2: [40, 50, 60]}
    test_ratings = pd.DataFrame({"user_id": [1, 2], "movie_id": [10, 99]})

    metrics = evaluate_top_k(recommendations, test_ratings, k=3)

    assert metrics["precision_at_k"] == 1 / 6
    assert metrics["recall_at_k"] == 0.5
    assert metrics["hit_rate_at_k"] == 0.5
    assert metrics["ndcg_at_k"] > 0


def test_evaluate_top_k_returns_zeroes_when_no_ranked_results() -> None:
    metrics = evaluate_top_k({}, pd.DataFrame({"user_id": [1], "movie_id": [10]}), k=5)
    assert metrics == {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "hit_rate_at_k": 0.0,
        "ndcg_at_k": 0.0,
    }
