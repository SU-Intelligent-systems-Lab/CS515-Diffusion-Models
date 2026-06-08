"""Fail when generated or local-only files are tracked by Git."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Sequence
from pathlib import PurePosixPath

FORBIDDEN_DIRECTORIES = {
    ".codex_tools",
    ".idea",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    ".vscode",
    "__pycache__",
    "data",
    "report_assets",
    "runs",
}
FORBIDDEN_PREFIXES = ("outputs",)
FORBIDDEN_SUFFIXES = {
    ".aux",
    ".bat",
    ".ckpt",
    ".egg-info",
    ".log",
    ".out",
    ".pdf",
    ".pt",
    ".pth",
    ".pyc",
    ".safetensors",
    ".synctex.gz",
    ".tex",
}


def tracked_files() -> list[str]:
    """Return repository paths currently present in the Git index."""

    result = subprocess.run(
        ["git", "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()]


def is_forbidden(path: str) -> bool:
    """Return whether a tracked path is local or generated."""

    normalized = path.lower()
    parts = PurePosixPath(normalized).parts
    if any(part in FORBIDDEN_DIRECTORIES or part.endswith(".egg-info") for part in parts):
        return True
    if parts and any(parts[0].startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
        return True
    return any(normalized.endswith(suffix) for suffix in FORBIDDEN_SUFFIXES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="Only set the exit code")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    violations = [path for path in tracked_files() if is_forbidden(path)]
    if violations:
        if not args.quiet:
            print("Generated or local-only files are still tracked:")
            for path in violations:
                print(f"  {path}")
            print("\nRebuild the index after reviewing README.md: git rm -r --cached . && git add .")
        return 1
    if not args.quiet:
        print("Repository index is clean: only publishable files are tracked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
