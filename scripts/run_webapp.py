"""Start the Galaxy Shape AI web app (CPU inference) on the host and port from the config.

Usage (from the project root):
    python scripts/run_webapp.py
"""

from __future__ import annotations

import argparse
import sys

from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.webapp import create_app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)
    app = create_app(cfg)
    web_cfg = cfg["webapp"]
    print(f"Open http://{web_cfg['host']}:{web_cfg['port']} in your browser.")
    app.run(host=web_cfg["host"], port=web_cfg["port"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
