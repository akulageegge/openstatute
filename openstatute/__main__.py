"""Enable `python3 -m openstatute ...` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
