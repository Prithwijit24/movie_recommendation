from __future__ import annotations

import pandas as pd


class HybridRecommender:
    model_name = "hybrid"

    def __init__(self, collaborative, content, baseline, collaborative_weight: float = 0.5, content_weight: float = 0.3, baseline_weight: float = 0.2) -> None:
        self.collaborative = collaborative
        self.content = content
        self.baseline = baseline
        self.collaborative_weight = collaborative_weight
        self.content_weight = content_weight
        self.baseline_weight = baseline_weight
        self.metadata = None

    def fit(self, train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> "HybridRecommender":
        del train_ratings
        self.metadata = metadata
        return self

    def recommend(self, user_id: int, k: int = 10, anchor_title: str | None = None) -> pd.DataFrame:
        collaborative_df = self.collaborative.recommend(user_id, k=k * 3)[["movie_id", "score"]].rename(columns={"score": "collaborative_score"})
        baseline_df = self.baseline.recommend(user_id, k=k * 3)[["movie_id", "score"]].rename(columns={"score": "baseline_score"})

        if anchor_title:
            content_df = self.content.recommend_by_movie(anchor_title, k=k * 3)[["movie_id", "score"]].rename(columns={"score": "content_score"})
        else:
            content_df = self.content.recommend(user_id, k=k * 3)[["movie_id", "score"]].rename(columns={"score": "content_score"})

        merged = collaborative_df.merge(content_df, on="movie_id", how="outer").merge(baseline_df, on="movie_id", how="outer").fillna(0.0)
        merged["score"] = (
            merged["collaborative_score"] * self.collaborative_weight
            + merged["content_score"] * self.content_weight
            + merged["baseline_score"] * self.baseline_weight
        )
        merged = merged.sort_values("score", ascending=False).head(k)
        return merged.merge(self.metadata[["movie_id", "title", "genres"]], on="movie_id", how="left")
