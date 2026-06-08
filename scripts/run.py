"""Source-checkout entry point; installed users should run ``ldm``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from latent_ddpm.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
