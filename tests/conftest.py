"""Test-environment configuration for headless Matplotlib rendering."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantum-counterfactuality-matplotlib"),
)

