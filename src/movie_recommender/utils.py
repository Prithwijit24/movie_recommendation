from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def normalize_title(title: str) -> str:
    title = re.sub(r"\(\d{4}\)", "", title)
    title = re.sub(r"[^a-zA-Z0-9 ]+", " ", title)
    return re.sub(r"\s+", " ", title).strip().lower()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
