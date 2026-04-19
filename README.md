# CineStack: End-to-End Movie Recommendation System

CineStack is a MovieLens + TMDB recommendation project with baseline, collaborative, content-based, hybrid, machine-learning, and optional deep-learning models, packaged with a Streamlit UI, saved evaluation reports, and deployment assets.

## Project status

- Application root is this repository directory
- Runtime data lives in `data/`
- Source code lives in `src/movie_recommender/`
- Generated artifacts are written to `artifacts/` and `reports/`
- The maintained notebook is `notebooks/recommendation_pipeline.ipynb`

## Implemented models

| Model Key | Model Used in Code | Type |
|---|---|---|
| `user_item_matrix` | Popularity baseline using aggregate rating score and support | Baseline |
| `collaborative_filtering` | Item-item collaborative filtering with cosine similarity | Classical recommender |
| `content_based` | Content-based filtering with TF-IDF and cosine similarity over metadata | Classical recommender |
| `hybrid` | Weighted blend of collaborative, content, and baseline scores | Hybrid |
| `ml_regressor` | `HistGradientBoostingRegressor` re-ranker | Machine learning |
| `deep_learning` | Neural collaborative filtering with PyTorch embeddings and MLP layers | Deep learning |

## Project layout

```text
.
├── .github/workflows/
├── data/
├── k8s/
├── notebooks/
├── src/movie_recommender/
├── tests/
├── Dockerfile
├── QUICKSTART.md
├── docker-compose.yml
├── main.py
└── pyproject.toml
```

## Quickstart

See [QUICKSTART.md](./QUICKSTART.md) for the shortest setup path.

Typical local workflow:

```bash
uv venv .venv
source .venv/bin/activate
uv sync
uv run streamlit run src/movie_recommender/app.py
```

## Training and evaluation

Run:

```bash
uv run movie-recommender-train --max-ratings 250000 --top-k 10
```

Outputs:

- `artifacts/metrics/model_metrics.json`
- `artifacts/models/*.joblib`
- `reports/evaluation_summary.csv`
- `reports/evaluation_summary.md`

The evaluation summary includes:

- `precision_at_k`
- `recall_at_k`
- `hit_rate_at_k`
- `ndcg_at_k`
- model status and notes

## Streamlit UI

The app supports:

- user-level recommendations
- anchor-movie recommendations for content and hybrid models
- dataset summary metrics
- ratings distribution view
- implemented model inventory
- one-click pipeline execution with a visible evaluation table

Run:

```bash
uv run streamlit run src/movie_recommender/app.py
```

## Testing

Install test dependencies and run:

```bash
uv sync --extra test
uv run pytest
```

Current automated coverage includes:

- utility functions
- data preprocessing helpers
- leave-last-out split logic
- ranking metric evaluation
- evaluation table generation
- content recommender query-time similarity path

## CI/CD

GitHub Actions workflows are defined under `.github/workflows/`.

CI includes:

- build/import validation
- `pytest` test execution
- `ruff` linting
- `bandit` static code scanning
- `pip-audit` dependency vulnerability scanning
- Sonar analysis when configured

CD includes:

- Docker image build and publish to GHCR on `main` / `master`
- optional Kubernetes deployment when cluster credentials are provided

Required repository secrets / variables:

- secret: `SONAR_TOKEN`
- variable: `SONAR_PROJECT_KEY`
- variable: `SONAR_PROJECT_NAME`
- variable: `SONAR_HOST_URL`
- variable: `SONAR_ORGANIZATION`
- secret: `KUBE_CONFIG_BASE64`
- variable: `K8S_NAMESPACE`

## Docker and Kubernetes

Docker:

```bash
docker build -t movie-recommender .
docker run -p 8501:8501 -e DATA_ROOT=/app/data -v "$(pwd)/data:/app/data:ro" movie-recommender
```

Docker Compose:

```bash
docker compose up --build
```

Kubernetes:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

## Notebooks

The maintained notebook is [recommendation_pipeline.ipynb](./notebooks/recommendation_pipeline.ipynb).

Other notebooks in `notebooks/` are legacy exploratory work and are documented in [notebooks/README.md](./notebooks/README.md).
