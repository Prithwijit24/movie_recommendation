# Notebook Status

The maintained notebook for this project is `recommendation_pipeline.ipynb`.

Notebook scope:

- data overview and EDA
- leave-last-out validation split summary
- full model training through the shared pipeline
- final evaluation table with implemented model names
- report artifact inspection

Current notebook inventory:

- `recommendation_pipeline.ipynb`: maintained, aligned with the code in `src/movie_recommender/`
- `Collaborative_filtering.ipynb`: legacy exploratory notebook from earlier experimentation
- `movie_reco.ipynb`: legacy content-based experimentation notebook
- `vector_db.ipynb`: separate RAG/vector-search experiment, not part of the deployed recommender pipeline
- `movie_reco.py`: legacy marimo scratch file, retained only as historical work and not used by the app or training pipeline

If you want a single notebook to review or present, use `recommendation_pipeline.ipynb`.
