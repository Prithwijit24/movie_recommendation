from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class Settings:
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_root: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_ROOT", Path(__file__).resolve().parents[2] / "data"))
    )
    artifacts_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2] / "artifacts")
    reports_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2] / "reports")
    random_state: int = 42
    top_k: int = 10
    min_user_interactions: int = 5
    min_item_interactions: int = 20
    max_ratings: int = 250_000
    deep_epochs: int = 3
    deep_batch_size: int = 2048
    candidate_pool_size: int = 200

    @property
    def movielens_movies_path(self) -> Path:
        return self.data_root / "movies.csv"

    @property
    def movielens_ratings_path(self) -> Path:
        return self.data_root / "ratings.csv"

    @property
    def tmdb_movies_path(self) -> Path:
        return self.data_root / "tmdb" / "tmdb_5000_movies.csv"

    @property
    def tmdb_credits_path(self) -> Path:
        return self.data_root / "tmdb" / "tmdb_5000_credits.csv"

    def ensure_directories(self) -> None:
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.reports_root.mkdir(parents=True, exist_ok=True)
