from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(slots=True)
class DatasetBundle:
    movies: pd.DataFrame
    ratings: pd.DataFrame
    metadata: pd.DataFrame


@dataclass(slots=True)
class EvaluationResult:
    model_name: str
    metrics: dict[str, float]
    notes: str | None = None


@dataclass(slots=True)
class Recommendation:
    movie_id: int
    title: str
    score: float
    metadata: dict[str, Any]
