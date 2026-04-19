# Quickstart

## Prerequisites

- Python 3.11+
- `uv`

## Local setup

```bash
uv venv .venv
source .venv/bin/activate
uv sync
```

Optional deep-learning stack:

```bash
uv sync --extra deep
```

Optional test dependencies:

```bash
uv sync --extra test
```

## Run the app

```bash
uv run streamlit run src/movie_recommender/app.py
```

## Run the training pipeline

```bash
uv run movie-recommender-train --max-ratings 250000 --top-k 10
```

## Run tests

```bash
uv run pytest
```

## Docker

```bash
docker build -t movie-recommender .
docker run -p 8501:8501 -e DATA_ROOT=/app/data -v "$(pwd)/data:/app/data:ro" movie-recommender
```
