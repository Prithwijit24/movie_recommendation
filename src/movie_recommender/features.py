from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_content_matrix(metadata: pd.DataFrame):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10_000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(metadata["content_text"])
    return vectorizer, matrix


def build_interaction_features(train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    user_stats = (
        train_ratings.groupby("user_id")
        .agg(user_mean_rating=("rating", "mean"), user_rating_count=("rating", "count"))
        .reset_index()
    )
    item_stats = (
        train_ratings.groupby("movie_id")
        .agg(item_mean_rating=("rating", "mean"), item_rating_count=("rating", "count"))
        .reset_index()
    )
    genre_dummies = metadata[["movie_id", "genres"]].copy()
    genre_dummies["genres"] = genre_dummies["genres"].fillna("").str.split()
    exploded = genre_dummies.explode("genres")
    exploded["value"] = 1
    genre_matrix = (
        exploded.pivot_table(index="movie_id", columns="genres", values="value", fill_value=0)
        .reset_index()
    )
    features = train_ratings.merge(user_stats, on="user_id", how="left").merge(item_stats, on="movie_id", how="left").merge(
        genre_matrix, on="movie_id", how="left"
    )
    features = features.fillna(0.0)
    feature_columns = [
        column
        for column in features.columns
        if column not in {"rating", "timestamp"}
    ]
    return features, feature_columns
