from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .base import BaseRecommender


class CollaborativeFilteringRecommender(BaseRecommender):
    model_name = "collaborative_filtering"

    def __init__(self) -> None:
        self.user_item = None
        self.similarity = None
        self.metadata = None
        self.movie_ids = None
        self.user_history: dict[int, set[int]] = {}

    def fit(self, train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> "CollaborativeFilteringRecommender":
        self.metadata = metadata
        self.user_history = train_ratings.groupby("user_id")["movie_id"].apply(set).to_dict()
        self.user_item = (
            train_ratings.pivot_table(index="user_id", columns="movie_id", values="rating", fill_value=0.0)
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        self.movie_ids = self.user_item.columns.to_numpy()
        item_matrix = self.user_item.T.values
        self.similarity = cosine_similarity(item_matrix)
        return self

    def recommend(self, user_id: int, k: int = 10) -> pd.DataFrame:
        if user_id not in self.user_item.index:
            return pd.DataFrame(columns=["movie_id", "score", "title", "genres"])

        user_vector = self.user_item.loc[user_id].to_numpy()
        scores = user_vector @ self.similarity
        ranked_idx = np.argsort(scores)[::-1]
        seen = self.user_history.get(user_id, set())
        movie_ids = [int(self.movie_ids[idx]) for idx in ranked_idx if int(self.movie_ids[idx]) not in seen]
        result = pd.DataFrame({"movie_id": movie_ids[:k], "score": [float(scores[idx]) for idx in ranked_idx if int(self.movie_ids[idx]) not in seen][:k]})
        return result.merge(self.metadata[["movie_id", "title", "genres"]], on="movie_id", how="left")
