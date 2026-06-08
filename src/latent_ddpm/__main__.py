"""Allow ``python -m latent_ddpm`` to behave like the ``ldm`` command."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
