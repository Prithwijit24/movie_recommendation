from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ..artifacts import save_metrics, save_model
from ..config import Settings
from ..data import load_datasets, split_ratings_leave_last_out
from ..evaluation import evaluate_top_k
from ..recommenders import (
    CollaborativeFilteringRecommender,
    ContentBasedRecommender,
    DeepLearningRecommender,
    HybridRecommender,
    MLRecommender,
    UserItemMatrixRecommender,
)


MODEL_LABELS = {
    "user_item_matrix": "Popularity Baseline (User-Item Matrix / Mean Rating Ranking)",
    "collaborative_filtering": "Item-Item Collaborative Filtering (Cosine Similarity)",
    "content_based": "Content-Based Filtering (TF-IDF + Cosine Similarity)",
    "hybrid": "Weighted Hybrid Recommender",
    "ml_regressor": "ML Re-Ranker (HistGradientBoostingRegressor)",
    "deep_learning": "Deep Learning Recommender (Neural Collaborative Filtering)",
}


def _batch_recommend(model, user_ids: list[int], k: int) -> dict[int, list[int]]:
    output = {}
    for user_id in user_ids:
        frame = model.recommend(int(user_id), k=k)
        output[int(user_id)] = frame["movie_id"].tolist()
    return output


def metrics_to_frame(metrics: dict) -> pd.DataFrame:
    rows = []
    for model_key, payload in metrics.items():
        if model_key == "settings":
            continue
        if isinstance(payload, dict) and payload.get("status") == "skipped":
            rows.append(
                {
                    "model_key": model_key,
                    "model_name": MODEL_LABELS.get(model_key, model_key),
                    "precision_at_k": None,
                    "recall_at_k": None,
                    "hit_rate_at_k": None,
                    "ndcg_at_k": None,
                    "status": payload["status"],
                    "notes": payload.get("reason", ""),
                }
            )
            continue
        rows.append(
            {
                "model_key": model_key,
                "model_name": MODEL_LABELS.get(model_key, model_key),
                "precision_at_k": payload.get("precision_at_k"),
                "recall_at_k": payload.get("recall_at_k"),
                "hit_rate_at_k": payload.get("hit_rate_at_k"),
                "ndcg_at_k": payload.get("ndcg_at_k"),
                "status": "completed",
                "notes": "",
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty and "ndcg_at_k" in frame.columns:
        frame = frame.sort_values(["status", "ndcg_at_k"], ascending=[True, False], na_position="last")
    return frame.reset_index(drop=True)


def save_evaluation_table(settings: Settings, metrics: dict) -> pd.DataFrame:
    frame = metrics_to_frame(metrics)
    reports_dir = settings.reports_root
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "evaluation_summary.csv"
    md_path = reports_dir / "evaluation_summary.md"
    frame.to_csv(csv_path, index=False)
    md_lines = [
        "# Evaluation Summary",
        "",
        "| Model | Precision@K | Recall@K | Hit Rate@K | NDCG@K | Status | Notes |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in frame.to_dict(orient="records"):
        md_lines.append(
            "| {model_name} | {precision} | {recall} | {hit_rate} | {ndcg} | {status} | {notes} |".format(
                model_name=row["model_name"],
                precision=_fmt_metric(row["precision_at_k"]),
                recall=_fmt_metric(row["recall_at_k"]),
                hit_rate=_fmt_metric(row["hit_rate_at_k"]),
                ndcg=_fmt_metric(row["ndcg_at_k"]),
                status=row["status"],
                notes=row["notes"] or "-",
            )
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return frame


def _fmt_metric(value) -> str:
    return "-" if value is None or pd.isna(value) else f"{float(value):.4f}"


def run_training(settings: Settings) -> dict:
    settings.ensure_directories()
    bundle = load_datasets(settings)
    train_ratings, test_ratings = split_ratings_leave_last_out(bundle.ratings)
    eval_user_ids = sorted(test_ratings["user_id"].unique())[:500]
    metrics = {
        "settings": {
            "random_state": settings.random_state,
            "top_k": settings.top_k,
            "max_ratings": settings.max_ratings,
            "min_user_interactions": settings.min_user_interactions,
            "min_item_interactions": settings.min_item_interactions,
        }
    }

    baseline = UserItemMatrixRecommender().fit(train_ratings, bundle.metadata)
    collaborative = CollaborativeFilteringRecommender().fit(train_ratings, bundle.metadata)
    content = ContentBasedRecommender().fit(train_ratings, bundle.metadata)
    hybrid = HybridRecommender(collaborative, content, baseline).fit(train_ratings, bundle.metadata)
    ml_model = MLRecommender(candidate_pool_size=settings.candidate_pool_size).fit(train_ratings, bundle.metadata)

    models = {
        baseline.model_name: baseline,
        collaborative.model_name: collaborative,
        content.model_name: content,
        hybrid.model_name: hybrid,
        ml_model.model_name: ml_model,
    }

    for name, model in models.items():
        recommendations = _batch_recommend(model, eval_user_ids, settings.top_k)
        metrics[name] = evaluate_top_k(recommendations, test_ratings[test_ratings["user_id"].isin(eval_user_ids)], settings.top_k)
        save_model(settings, name, model)

    try:
        deep_model = DeepLearningRecommender(epochs=settings.deep_epochs, batch_size=settings.deep_batch_size).fit(train_ratings, bundle.metadata)
        deep_recommendations = _batch_recommend(deep_model, eval_user_ids, settings.top_k)
        metrics[deep_model.model_name] = evaluate_top_k(
            deep_recommendations,
            test_ratings[test_ratings["user_id"].isin(eval_user_ids)],
            settings.top_k,
        )
        save_model(settings, deep_model.model_name, deep_model)
    except ImportError as exc:
        metrics["deep_learning"] = {"status": "skipped", "reason": str(exc)}

    save_metrics(settings, metrics)
    save_evaluation_table(settings, metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate movie recommender models.")
    parser.add_argument("--max-ratings", type=int, default=250_000, help="Maximum number of ratings to use from the MovieLens dataset.")
    parser.add_argument("--top-k", type=int, default=10, help="Cutoff for ranking metrics.")
    args = parser.parse_args()

    settings = Settings(max_ratings=args.max_ratings, top_k=args.top_k)
    metrics = run_training(settings)
    evaluation_table = metrics_to_frame(metrics)
    print(asdict(settings))
    print(metrics)
    print(evaluation_table.to_string(index=False))


if __name__ == "__main__":
    main()
