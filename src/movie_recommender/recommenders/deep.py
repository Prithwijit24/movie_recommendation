from __future__ import annotations

import pandas as pd

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


class _NeuralCollaborativeFiltering(nn.Module if nn is not None else object):
    def __init__(self, user_count: int, item_count: int, embedding_dim: int = 64) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(user_count, embedding_dim)
        self.item_embedding = nn.Embedding(item_count, embedding_dim)
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, user_idx, item_idx):
        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)
        return self.layers(torch.cat([user_vec, item_vec], dim=1)).squeeze(1)


class DeepLearningRecommender:
    model_name = "deep_learning"

    def __init__(self, epochs: int = 3, batch_size: int = 2048) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.user_mapping = {}
        self.item_mapping = {}
        self.inverse_item_mapping = {}
        self.model = None
        self.metadata = None
        self.train_ratings = None
        self.device = "cpu"

    def fit(self, train_ratings: pd.DataFrame, metadata: pd.DataFrame) -> "DeepLearningRecommender":
        if torch is None:
            raise ImportError("PyTorch is required for the deep learning recommender.")

        self.metadata = metadata
        self.train_ratings = train_ratings
        users = sorted(train_ratings["user_id"].unique())
        items = sorted(train_ratings["movie_id"].unique())
        self.user_mapping = {user_id: idx for idx, user_id in enumerate(users)}
        self.item_mapping = {movie_id: idx for idx, movie_id in enumerate(items)}
        self.inverse_item_mapping = {idx: movie_id for movie_id, idx in self.item_mapping.items()}

        encoded = train_ratings.copy()
        encoded["user_idx"] = encoded["user_id"].map(self.user_mapping)
        encoded["item_idx"] = encoded["movie_id"].map(self.item_mapping)
        encoded = encoded.dropna(subset=["user_idx", "item_idx"])

        dataset = TensorDataset(
            torch.tensor(encoded["user_idx"].astype(int).to_numpy(), dtype=torch.long),
            torch.tensor(encoded["item_idx"].astype(int).to_numpy(), dtype=torch.long),
            torch.tensor(encoded["rating"].astype(float).to_numpy(), dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = _NeuralCollaborativeFiltering(len(self.user_mapping), len(self.item_mapping))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        self.model.train()
        for _ in range(self.epochs):
            for user_idx, item_idx, rating in loader:
                optimizer.zero_grad()
                prediction = self.model(user_idx, item_idx)
                loss = loss_fn(prediction, rating)
                loss.backward()
                optimizer.step()
        return self

    def recommend(self, user_id: int, k: int = 10) -> pd.DataFrame:
        if torch is None or self.model is None or user_id not in self.user_mapping:
            return pd.DataFrame(columns=["movie_id", "score", "title", "genres"])
        seen = set(self.train_ratings.loc[self.train_ratings["user_id"] == user_id, "movie_id"])
        candidate_items = [movie_id for movie_id in self.item_mapping if movie_id not in seen]
        if not candidate_items:
            return pd.DataFrame(columns=["movie_id", "score", "title", "genres"])
        self.model.eval()
        user_tensor = torch.full((len(candidate_items),), self.user_mapping[user_id], dtype=torch.long)
        item_tensor = torch.tensor([self.item_mapping[movie_id] for movie_id in candidate_items], dtype=torch.long)
        with torch.no_grad():
            scores = self.model(user_tensor, item_tensor).numpy()
        ranked = (
            pd.DataFrame({"movie_id": candidate_items, "score": scores})
            .sort_values("score", ascending=False)
            .head(k)
        )
        return ranked.merge(self.metadata[["movie_id", "title", "genres"]], on="movie_id", how="left")
