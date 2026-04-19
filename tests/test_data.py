from __future__ import annotations

import pandas as pd

from movie_recommender.config import Settings
from movie_recommender.data import (
    _extract_director,
    _extract_names,
    _filter_ratings,
    _safe_literal_eval,
    split_ratings_leave_last_out,
)


def test_safe_literal_eval_returns_empty_list_for_invalid_input() -> None:
    assert _safe_literal_eval("not-a-list") == []


def test_extract_names_honors_limit() -> None:
    value = "[{'name': 'Tom Hanks'}, {'name': 'Tim Allen'}]"
    assert _extract_names(value, limit=1) == "Tom_Hanks"


def test_extract_director_returns_matching_name() -> None:
    value = "[{'job': 'Producer', 'name': 'A'}, {'job': 'Director', 'name': 'Jane Doe'}]"
    assert _extract_director(value) == "Jane_Doe"


def test_filter_ratings_applies_count_thresholds() -> None:
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3],
            "movie_id": [10, 11, 10, 12, 10],
            "rating": [4.0, 5.0, 3.5, 4.5, 2.0],
            "timestamp": pd.to_datetime([1, 2, 3, 4, 5], unit="s"),
        }
    )
    settings = Settings(min_user_interactions=2, min_item_interactions=2, max_ratings=0)

    filtered = _filter_ratings(ratings, settings)

    assert filtered[["user_id", "movie_id"]].to_dict(orient="records") == [
        {"user_id": 1, "movie_id": 10},
        {"user_id": 2, "movie_id": 10},
    ]


def test_split_ratings_leave_last_out_keeps_latest_item_per_user() -> None:
    ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "movie_id": [10, 11, 20, 21],
            "rating": [4.0, 5.0, 3.5, 4.5],
            "timestamp": pd.to_datetime([1, 2, 3, 4], unit="s"),
        }
    )

    train, test = split_ratings_leave_last_out(ratings)

    assert test[["user_id", "movie_id"]].to_dict(orient="records") == [
        {"user_id": 1, "movie_id": 11},
        {"user_id": 2, "movie_id": 21},
    ]
    assert train[["user_id", "movie_id"]].to_dict(orient="records") == [
        {"user_id": 1, "movie_id": 10},
        {"user_id": 2, "movie_id": 20},
    ]
