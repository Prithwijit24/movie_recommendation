from __future__ import annotations

import pandas as pd
from scipy.sparse import csr_matrix

from .base import BaseRecommender


class UserItemMatrixRecommender(BaseRecommender):
    model_name = "user_item_matrix"

    def __init__(self) -> None:
        self.user_item_matrix = None
        self.metadata = None
        self.popular_items = None
        self.user_history: dict[int, set[int]] = {}

    def fit(self, train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> "UserItemMatrixRecommender":
        self.metadata = metadata
        self.user_history = train_ratings.groupby("user_id")["movie_id"].apply(set).to_dict()
        pivot = (
            train_ratings.pivot_table(index="user_id", columns="movie_id", values="rating", fill_value=0.0)
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        self.user_item_matrix = csr_matrix(pivot.values)
        self.popular_items = (
            train_ratings.groupby("movie_id")["rating"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "score", "count": "support"})
            .sort_values(["score", "support"], ascending=[False, False])
            .reset_index()
        )
        return self

    def recommend(self, user_id: int, k: int = 10) -> pd.DataFrame:
        seen = self.user_history.get(user_id, set())
        ranked = self.popular_items[~self.popular_items["movie_id"].isin(seen)].head(k)
        return ranked.merge(self.metadata[["movie_id", "title", "genres"]], on="movie_id", how="left")
