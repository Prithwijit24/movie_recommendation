from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseRecommender(ABC):
    model_name = "base"

    @abstractmethod
    def fit(self, train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> "BaseRecommender":
        raise NotImplementedError

    @abstractmethod
    def recommend(self, user_id: int, k: int = 10) -> pd.DataFrame:
        raise NotImplementedError
