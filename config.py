"""Load UTF-8 project inputs independently of the working directory."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_json(filename: str) -> dict:
    """Read a JSON object from the project directory."""
    with (ROOT / filename).open(encoding="utf-8") as file:
        return json.load(file)


CATALOG = load_json("catalog.json")
