"""Download Galaxy10 DECaLS with resume support and verify its SHA256.

Usage (from the project root):
    python scripts/download_galaxy10.py [--config configs/classify.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.download import download_verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        download_verified(
            cfg["dataset"]["url"], Path(cfg["paths"]["raw_h5"]), cfg["dataset"]["sha256"]
        )
    except RuntimeError as err:
        print(err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
