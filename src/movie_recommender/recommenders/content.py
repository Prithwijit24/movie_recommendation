from __future__ import annotations

import pandas as pd
from sklearn.metrics.pairwise import linear_kernel

from ..features import build_content_matrix


class ContentBasedRecommender:
    model_name = "content_based"

    def __init__(self) -> None:
        self.metadata = None
        self.indices = None
        self.matrix = None
        self.title_lookup = None

    def fit(self, train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> "ContentBasedRecommender":
        del train_ratings
        self.metadata = metadata.drop_duplicates("movie_id").reset_index(drop=True)
        _, self.matrix = build_content_matrix(self.metadata)
        self.indices = pd.Series(self.metadata.index, index=self.metadata["movie_id"])
        self.title_lookup = pd.Series(self.metadata.index, index=self.metadata["title"].str.lower())
        return self

    def recommend_by_movie(self, movie_title: str, k: int = 10) -> pd.DataFrame:
        if self.matrix is None:
            return pd.DataFrame(columns=["movie_id", "title", "genres", "score"])

        idx = self.title_lookup.get(movie_title.lower())
        if idx is None:
            return pd.DataFrame(columns=["movie_id", "title", "genres", "score"])
        scores = linear_kernel(self.matrix[idx], self.matrix).ravel()
        ranked = [(row_idx, score) for row_idx, score in enumerate(scores) if row_idx != idx]
        ranked.sort(key=lambda item: item[1], reverse=True)
        ranked = ranked[:k]
        result = self.metadata.iloc[[row_idx for row_idx, _ in ranked]][["movie_id", "title", "genres"]].copy()
        result["score"] = [float(score) for _, score in ranked]
        return result

    def recommend(self, user_id: int, k: int = 10) -> pd.DataFrame:
        del user_id
        popular = self.metadata[["movie_id", "title", "genres", "vote_average", "popularity"]].copy()
        popular["score"] = popular["vote_average"] + popular["popularity"] / 100.0
        return popular.sort_values("score", ascending=False).head(k)
