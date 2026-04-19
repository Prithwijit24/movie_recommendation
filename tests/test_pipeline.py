from __future__ import annotations

import pandas as pd

from movie_recommender.config import Settings
from movie_recommender.pipeline.train import metrics_to_frame, save_evaluation_table
from movie_recommender.recommenders.content import ContentBasedRecommender


def test_metrics_to_frame_preserves_skipped_models() -> None:
    metrics = {
        "settings": {"top_k": 10},
        "collaborative_filtering": {
            "precision_at_k": 0.2,
            "recall_at_k": 0.3,
            "hit_rate_at_k": 0.4,
            "ndcg_at_k": 0.5,
        },
        "deep_learning": {"status": "skipped", "reason": "PyTorch missing"},
    }

    frame = metrics_to_frame(metrics)

    assert list(frame["model_key"]) == ["collaborative_filtering", "deep_learning"]
    assert frame.loc[frame["model_key"] == "deep_learning", "status"].item() == "skipped"


def test_save_evaluation_table_writes_csv_and_markdown(tmp_path) -> None:
    settings = Settings(
        artifacts_root=tmp_path / "artifacts",
        reports_root=tmp_path / "reports",
    )
    metrics = {
        "settings": {"top_k": 10},
        "user_item_matrix": {
            "precision_at_k": 0.1,
            "recall_at_k": 0.2,
            "hit_rate_at_k": 0.3,
            "ndcg_at_k": 0.4,
        },
    }

    frame = save_evaluation_table(settings, metrics)

    assert not frame.empty
    assert (tmp_path / "reports" / "evaluation_summary.csv").exists()
    assert (tmp_path / "reports" / "evaluation_summary.md").exists()


def test_content_recommender_scores_without_dense_similarity_matrix() -> None:
    metadata = pd.DataFrame(
        {
            "movie_id": [1, 2, 3],
            "title": ["Alpha", "Alpha Returns", "Comedy Night"],
            "genres": ["Action", "Action", "Comedy"],
            "overview": ["hero saves city", "hero returns to city", "standup special"],
            "keywords_text": ["hero city", "hero city sequel", "standup comedy"],
            "genres_text": ["action", "action", "comedy"],
            "cast_text": ["actor_one", "actor_one", "comic_one"],
            "director_text": ["director_a", "director_a", "director_b"],
            "vote_average": [7.0, 8.0, 6.0],
            "popularity": [90.0, 120.0, 30.0],
            "content_text": [
                "Action hero saves city hero city action actor_one director_a",
                "Action hero returns to city hero city sequel action actor_one director_a",
                "Comedy standup special standup comedy comedy comic_one director_b",
            ],
        }
    )

    recommender = ContentBasedRecommender().fit(pd.DataFrame(), metadata)
    recommendations = recommender.recommend_by_movie("Alpha", k=2)

    assert recommender.matrix is not None
    assert recommendations.iloc[0]["title"] == "Alpha Returns"
