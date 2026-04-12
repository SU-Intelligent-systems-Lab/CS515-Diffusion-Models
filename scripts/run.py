"""CLI entrypoint for the compact latent DDPM project."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from latent_ddpm.cli import build_parser, run_cli


def main() -> None:
    """Parse CLI arguments and execute the selected command."""

    parser = build_parser()
    args = parser.parse_args()
    run_cli(args)


if __name__ == "__main__":
    main()
