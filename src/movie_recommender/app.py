from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

if __package__ in {None, ""}:
    SRC_ROOT = Path(__file__).resolve().parents[1]
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from movie_recommender.config import Settings
    from movie_recommender.data import load_datasets, split_ratings_leave_last_out
    from movie_recommender.pipeline.train import MODEL_LABELS, metrics_to_frame, run_training
    from movie_recommender.recommenders import (
        CollaborativeFilteringRecommender,
        ContentBasedRecommender,
        DeepLearningRecommender,
        HybridRecommender,
        MLRecommender,
        UserItemMatrixRecommender,
    )
else:
    from .config import Settings
    from .data import load_datasets, split_ratings_leave_last_out
    from .pipeline.train import MODEL_LABELS, metrics_to_frame, run_training
    from .recommenders import (
        CollaborativeFilteringRecommender,
        ContentBasedRecommender,
        DeepLearningRecommender,
        HybridRecommender,
        MLRecommender,
        UserItemMatrixRecommender,
    )


@st.cache_resource
def build_models():
    settings = Settings()
    bundle = load_datasets(settings)
    train_ratings, _ = split_ratings_leave_last_out(bundle.ratings)
    baseline = UserItemMatrixRecommender().fit(train_ratings, bundle.metadata)
    collaborative = CollaborativeFilteringRecommender().fit(train_ratings, bundle.metadata)
    content = ContentBasedRecommender().fit(train_ratings, bundle.metadata)
    hybrid = HybridRecommender(collaborative, content, baseline).fit(train_ratings, bundle.metadata)
    ml_model = MLRecommender(candidate_pool_size=settings.candidate_pool_size).fit(train_ratings, bundle.metadata)
    try:
        deep_model = DeepLearningRecommender(epochs=1, batch_size=settings.deep_batch_size).fit(train_ratings, bundle.metadata)
    except ImportError:
        deep_model = None
    return settings, bundle, {
        "User-Item Matrix": baseline,
        "Collaborative Filtering": collaborative,
        "Content-Based": content,
        "Hybrid": hybrid,
        "ML Re-Ranker": ml_model,
        "Deep Learning": deep_model,
    }


def main() -> None:
    st.set_page_config(page_title="CineStack Recommender", page_icon="🎬", layout="wide")
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(246, 194, 62, 0.18), transparent 30%),
                radial-gradient(circle at top right, rgba(224, 80, 57, 0.16), transparent 28%),
                linear-gradient(135deg, #0f172a 0%, #111827 55%, #1f2937 100%);
            color: #f8fafc;
        }
        .hero {
            padding: 1.75rem 2rem;
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(255,255,255,0.09), rgba(255,255,255,0.03));
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 20px 60px rgba(15, 23, 42, 0.35);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero">
            <h1>CineStack Recommender Lab</h1>
            <p>Classical recommenders, machine learning re-ranking, and neural collaborative filtering in one deployable stack.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    settings, bundle, models = build_models()
    st.sidebar.header("Controls")
    selected_model = st.sidebar.selectbox("Model family", list(models))
    user_id = int(st.sidebar.selectbox("User ID", sorted(bundle.ratings["user_id"].unique())[:1000]))
    anchor_title = st.sidebar.selectbox("Anchor movie for content / hybrid", sorted(bundle.movies["title"].head(500).tolist()))
    top_k = st.sidebar.slider("Top K", min_value=5, max_value=20, value=settings.top_k)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader(f"Recommendations using {selected_model}")
        model = models[selected_model]
        if model is None:
            st.warning("PyTorch is not installed in the current environment, so the deep-learning recommender is unavailable.")
        else:
            if selected_model == "Content-Based":
                recommendations = model.recommend_by_movie(anchor_title, k=top_k)
            elif selected_model == "Hybrid":
                recommendations = model.recommend(user_id=user_id, k=top_k, anchor_title=anchor_title)
            else:
                recommendations = model.recommend(user_id=user_id, k=top_k)
            st.dataframe(recommendations, use_container_width=True)

    with col2:
        st.subheader("Dataset Snapshot")
        st.metric("Movies", f"{len(bundle.movies):,}")
        st.metric("Ratings", f"{len(bundle.ratings):,}")
        st.metric("Users", f"{bundle.ratings['user_id'].nunique():,}")

        if st.button("Run Full Evaluation Pipeline"):
            with st.spinner("Training and evaluating all models..."):
                metrics = run_training(settings)
            st.success("Pipeline finished.")
            st.dataframe(metrics_to_frame(metrics), use_container_width=True)
            st.code(json.dumps(metrics, indent=2))

    st.subheader("Ratings Distribution")
    ratings_hist = pd.DataFrame(bundle.ratings["rating"].value_counts().sort_index()).reset_index()
    ratings_hist.columns = ["rating", "count"]
    st.bar_chart(ratings_hist.set_index("rating"))

    st.subheader("Implemented Models")
    model_table = pd.DataFrame(
        [{"model_key": key, "model_name": value} for key, value in MODEL_LABELS.items()]
    )
    st.dataframe(model_table, use_container_width=True)


if __name__ == "__main__":
    main()
