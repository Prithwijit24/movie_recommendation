from __future__ import annotations

import json

from movie_recommender.utils import normalize_title, slugify, write_json


def test_slugify_normalizes_text() -> None:
    assert slugify("The Dark Knight: Rises") == "the-dark-knight-rises"


def test_normalize_title_removes_year_and_punctuation() -> None:
    assert normalize_title("Toy Story (1995)!") == "toy story"


def test_write_json_creates_parent_directory(tmp_path) -> None:
    output_path = tmp_path / "nested" / "payload.json"
    payload = {"status": "ok", "count": 3}

    write_json(output_path, payload)

    assert json.loads(output_path.read_text(encoding="utf-8")) == payload
