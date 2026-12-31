"""Writing analysis tables and run metadata."""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
import numpy as np


def write_csv(rows: Sequence[Mapping[str, object]], path: str | Path) -> Path:
    """Write uniform rows to a CSV file, creating its directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return destination


def write_metadata(settings: Mapping[str, object], path: str | Path) -> Path:
    """Record the settings of a run together with the library versions."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        **settings,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    destination.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return destination
