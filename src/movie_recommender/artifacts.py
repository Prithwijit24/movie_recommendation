from __future__ import annotations

import joblib

from .config import Settings
from .utils import write_json


def save_model(settings: Settings, model_name: str, model) -> None:
    path = settings.artifacts_root / "models" / f"{model_name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def save_metrics(settings: Settings, metrics: dict) -> None:
    write_json(settings.artifacts_root / "metrics" / "model_metrics.json", metrics)
