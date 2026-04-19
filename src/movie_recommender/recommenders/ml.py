from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..features import build_interaction_features


class MLRecommender:
    model_name = "ml_regressor"

    def __init__(self, candidate_pool_size: int = 200) -> None:
        self.model = HistGradientBoostingRegressor(max_depth=8, learning_rate=0.05, random_state=42)
        self.feature_columns: list[str] = []
        self.metadata = None
        self.train_ratings = None
        self.candidate_pool_size = candidate_pool_size
        self.user_stats = None
        self.item_stats = None

    def fit(self, train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> "MLRecommender":
        features, feature_columns = build_interaction_features(train_ratings, metadata)
        self.model.fit(features[feature_columns], features["rating"])
        self.feature_columns = feature_columns
        self.metadata = metadata
        self.train_ratings = train_ratings
        self.user_stats = (
            train_ratings.groupby("user_id")
            .agg(user_mean_rating=("rating", "mean"), user_rating_count=("rating", "count"))
            .reset_index()
        )
        self.item_stats = (
            train_ratings.groupby("movie_id")
            .agg(item_mean_rating=("rating", "mean"), item_rating_count=("rating", "count"))
            .reset_index()
        )
        return self

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        prediction_frame = frame.copy()
        prediction_frame["score"] = self.model.predict(prediction_frame[self.feature_columns])
        return prediction_frame

    def recommend(self, user_id: int, k: int = 10) -> pd.DataFrame:
        seen = set(self.train_ratings.loc[self.train_ratings["user_id"] == user_id, "movie_id"])
        candidate_items = (
            self.train_ratings.groupby("movie_id")["rating"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "item_mean_rating", "count": "item_rating_count"})
            .sort_values(["item_mean_rating", "item_rating_count"], ascending=[False, False])
            .head(self.candidate_pool_size)
            .reset_index()[["movie_id"]]
        )
        candidate_items = candidate_items[~candidate_items["movie_id"].isin(seen)]
        frame = candidate_items.assign(user_id=user_id)
        frame = frame.merge(self.user_stats, on="user_id", how="left").merge(self.item_stats, on="movie_id", how="left").merge(
            self.metadata[["movie_id", "genres"]], on="movie_id", how="left"
        )
        frame["genres"] = frame["genres"].fillna("").str.split()
        exploded = frame[["movie_id", "genres"]].explode("genres")
        exploded["value"] = 1
        genre_matrix = exploded.pivot_table(index="movie_id", columns="genres", values="value", fill_value=0).reset_index()
        frame = frame.drop(columns=["genres"]).merge(genre_matrix, on="movie_id", how="left").fillna(0.0)

        for column in self.feature_columns:
            if column not in frame.columns:
                frame[column] = 0.0

        ranked = self.predict_frame(frame).sort_values("score", ascending=False).head(k)
        return ranked.merge(self.metadata[["movie_id", "title", "genres"]], on="movie_id", how="left")
