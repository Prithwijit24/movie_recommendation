from __future__ import annotations

import ast

import pandas as pd

from .config import Settings
from .schemas import DatasetBundle
from .utils import normalize_title


def _safe_literal_eval(value: str) -> list[dict]:
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def _extract_names(value: str, limit: int | None = None) -> str:
    items = _safe_literal_eval(value)
    names = [item.get("name", "") for item in items if item.get("name")]
    if limit is not None:
        names = names[:limit]
    return " ".join(name.replace(" ", "_") for name in names)


def _extract_director(value: str) -> str:
    for member in _safe_literal_eval(value):
        if member.get("job") == "Director":
            return str(member.get("name", "")).replace(" ", "_")
    return ""


def load_datasets(settings: Settings) -> DatasetBundle:
    movies = pd.read_csv(settings.movielens_movies_path)
    ratings = pd.read_csv(settings.movielens_ratings_path)
    tmdb_movies = pd.read_csv(settings.tmdb_movies_path)
    tmdb_credits = pd.read_csv(settings.tmdb_credits_path)

    movies = movies.rename(columns={"movieId": "movie_id"})
    ratings = ratings.rename(columns={"userId": "user_id", "movieId": "movie_id"})
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s", errors="coerce")

    ratings = _filter_ratings(ratings, settings)

    tmdb_movies = tmdb_movies.rename(columns={"id": "tmdb_id"})
    tmdb_credits = tmdb_credits.rename(columns={"movie_id": "tmdb_id"})
    tmdb = tmdb_movies.merge(tmdb_credits[["tmdb_id", "cast", "crew"]], on="tmdb_id", how="left")
    tmdb["normalized_title"] = tmdb["title"].map(normalize_title)
    tmdb["overview"] = tmdb["overview"].fillna("")
    tmdb["keywords_text"] = tmdb["keywords"].fillna("").map(_extract_names)
    tmdb["genres_text"] = tmdb["genres"].fillna("").map(_extract_names)
    tmdb["cast_text"] = tmdb["cast"].fillna("").map(lambda value: _extract_names(value, limit=5))
    tmdb["director_text"] = tmdb["crew"].fillna("").map(_extract_director)

    movies["normalized_title"] = movies["title"].map(normalize_title)
    metadata = movies.merge(
        tmdb[
            [
                "normalized_title",
                "overview",
                "keywords_text",
                "genres_text",
                "cast_text",
                "director_text",
                "vote_average",
                "popularity",
            ]
        ],
        on="normalized_title",
        how="left",
    )
    metadata["genres"] = metadata["genres"].fillna("").str.replace("|", " ", regex=False)
    metadata["overview"] = metadata["overview"].fillna("")
    metadata["keywords_text"] = metadata["keywords_text"].fillna("")
    metadata["genres_text"] = metadata["genres_text"].fillna("")
    metadata["cast_text"] = metadata["cast_text"].fillna("")
    metadata["director_text"] = metadata["director_text"].fillna("")
    metadata["vote_average"] = metadata["vote_average"].fillna(0.0)
    metadata["popularity"] = metadata["popularity"].fillna(0.0)
    metadata["content_text"] = (
        metadata["genres"]
        + " "
        + metadata["overview"]
        + " "
        + metadata["keywords_text"]
        + " "
        + metadata["genres_text"]
        + " "
        + metadata["cast_text"]
        + " "
        + metadata["director_text"]
    ).str.strip()

    return DatasetBundle(movies=movies, ratings=ratings, metadata=metadata)


def _filter_ratings(ratings: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    if settings.max_ratings and len(ratings) > settings.max_ratings:
        ratings = ratings.sort_values("timestamp").tail(settings.max_ratings)

    user_counts = ratings.groupby("user_id")["movie_id"].transform("count")
    item_counts = ratings.groupby("movie_id")["user_id"].transform("count")
    return ratings[(user_counts >= settings.min_user_interactions) & (item_counts >= settings.min_item_interactions)].copy()


def split_ratings_leave_last_out(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = ratings.sort_values(["user_id", "timestamp", "movie_id"])
    test = ordered.groupby("user_id").tail(1)
    train = ordered.drop(index=test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)
