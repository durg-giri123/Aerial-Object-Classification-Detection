"""CLI entrypoint to run dataset audit, EDA, statistical tests, and figure generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_output_dirs, load_config
from src.data.eda import run_eda


def main() -> None:
    cfg = load_config()
    ensure_output_dirs(cfg)
    summary = run_eda(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
