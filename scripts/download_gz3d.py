"""Download Galaxy Zoo: 3D mask files (SHA1-checked) for galaxies with spiral or bar drawings.

Usage (from the project root):
    python scripts/download_gz3d.py [--config configs/segment.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from galaxy_ai.config import load_config
from galaxy_ai.data.gz3d import (
    MASKS_SUBDIR,
    load_gz3d_metadata,
    mask_file_name,
    read_sha1sums,
    select_annotated_galaxies,
)
from galaxy_ai.data.unseen import fetch_bytes

SEGMENT_CONFIG = Path("configs/segment.yaml")
MASKS_MANIFEST = "masks_manifest.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(SEGMENT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)
    gz_cfg = cfg["gz3d"]
    gz3d_dir = Path(cfg["paths"]["gz3d_dir"])
    masks_dir = gz3d_dir / MASKS_SUBDIR
    masks_dir.mkdir(parents=True, exist_ok=True)
    user_agent = cfg["images"]["user_agent"]
    timeout = gz_cfg["request_timeout_s"]

    for name in (gz_cfg["sha1_file"], gz_cfg["metadata_file"]):
        if not (gz3d_dir / name).is_file():
            data = fetch_bytes(f"{gz_cfg['base_url']}/{name}", user_agent, timeout)
            (gz3d_dir / name).write_bytes(data)
    sums = read_sha1sums(gz3d_dir / gz_cfg["sha1_file"])
    meta_sha1 = hashlib.sha1((gz3d_dir / gz_cfg["metadata_file"]).read_bytes()).hexdigest().upper()
    if sums.get(gz_cfg["metadata_file"], meta_sha1) != meta_sha1:
        raise RuntimeError(f"SHA1 mismatch for {gz_cfg['metadata_file']}; delete it and re-run.")

    chosen = select_annotated_galaxies(
        load_gz3d_metadata(gz3d_dir / gz_cfg["metadata_file"]), gz_cfg["min_votes"]
    )
    names = [mask_file_name(n) for n in chosen["file_name"]]
    print(f"{len(names)} galaxies with >= {gz_cfg['min_votes']} spiral or bar votes")

    def fetch_mask_file(name: str) -> str:
        path = masks_dir / name
        expected = sums.get(name)
        if expected is None:
            return "no checksum listed"
        if path.is_file() and hashlib.sha1(path.read_bytes()).hexdigest().upper() == expected:
            return "ok"
        try:
            data = fetch_bytes(f"{gz_cfg['base_url']}/{name}", user_agent, timeout)
        except OSError as err:
            return f"download error: {err}"
        if hashlib.sha1(data).hexdigest().upper() != expected:
            return "checksum mismatch"
        path.write_bytes(data)
        return "ok"

    with ThreadPoolExecutor(max_workers=gz_cfg["download_workers"]) as pool:
        status = list(tqdm(pool.map(fetch_mask_file, names), total=len(names), desc="masks"))
    failed = [(n, s) for n, s in zip(names, status, strict=True) if s != "ok"]
    pd.DataFrame({"mask_file": names, "status": status}).to_csv(
        gz3d_dir / MASKS_MANIFEST, index=False
    )
    print(f"{len(names) - len(failed)} of {len(names)} mask files OK")
    for name, reason in failed[:10]:
        print(f"  {name}: {reason}")
    if failed:
        print("Re-run the script to retry the failed files.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
