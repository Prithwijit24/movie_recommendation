FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock* README.md ./
COPY src ./src
COPY main.py ./

RUN uv sync --frozen || uv sync

EXPOSE 8501

CMD ["uv", "run", "streamlit", "run", "src/movie_recommender/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
