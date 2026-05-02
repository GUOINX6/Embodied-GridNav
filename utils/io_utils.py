"""I/O helpers for result persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


def save_json(data: Dict[str, object], path: Path) -> None:
    """Save a dictionary as pretty JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_metrics_csv(rows: Iterable[Dict[str, object]], path: Path) -> None:
    """Save metric rows as a CSV file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows))
    df.to_csv(path, index=False)
