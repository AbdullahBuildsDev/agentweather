"""Load key=value pairs from a local .env into the process environment.

Used for local runs only; in CI the same variables come from the workflow secrets.
Existing environment values are never overwritten.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())
