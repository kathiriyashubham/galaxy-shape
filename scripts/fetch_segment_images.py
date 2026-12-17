"""Download DESI cutouts covering the same sky patch as each selected Galaxy Zoo: 3D mask.

Usage (from the project root):
    python scripts/fetch_segment_images.py [--config configs/segment.yaml]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from galaxy_ai.config import load_config
from galaxy_ai.data.gz3d import (
    MASKS_SUBDIR,
    desi_pixscale,
    drawing_counts,
    load_gz3d_metadata,
    mask_file_name,
    select_annotated_galaxies,
)
from galaxy_ai.data.unseen import CUTOUT_MANIFEST, cutout_url, decode_cutout, fetch_bytes

SEGMENT_CONFIG = Path("configs/segment.yaml")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(SEGMENT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)
    gz_cfg, img_cfg = cfg["gz3d"], cfg["images"]
    out_dir = Path(cfg["paths"]["segment_dir"])
    cut_dir = out_dir / "images"
    cut_dir.mkdir(parents=True, exist_ok=True)
    size = img_cfg["image_size"]
    pixscale = round(desi_pixscale(gz_cfg["mask_size"], gz_cfg["mask_pixscale_arcsec"], size), 5)

    gz3d_dir = Path(cfg["paths"]["gz3d_dir"])
    meta = load_gz3d_metadata(gz3d_dir / gz_cfg["metadata_file"])
    chosen = select_annotated_galaxies(meta, gz_cfg["min_votes"])
    mask_paths = [gz3d_dir / MASKS_SUBDIR / mask_file_name(n) for n in chosen["file_name"]]
    missing = [p.name for p in mask_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} mask files missing (e.g. {missing[0]}); run download_gz3d.py first."
        )
    # Only galaxies volunteers actually drew on: an unasked task's empty mask means nothing.
    counts = [drawing_counts(p) for p in tqdm(mask_paths, desc="reading masks")]
    chosen = chosen.assign(
        n_spiral_volunteers=[c[0] for c in counts], n_bar_volunteers=[c[1] for c in counts]
    )
    chosen = chosen[(chosen["n_spiral_volunteers"] > 0) | (chosen["n_bar_volunteers"] > 0)]
    print(f"{len(chosen)} galaxies have spiral or bar drawings")

    def fetch_galaxy_image(row: tuple) -> str:
        path = cut_dir / f"{row.MANGAID.strip()}.jpg"
        if not path.exists():
            url = cutout_url(
                img_cfg["cutout_url"], row.ra, row.dec, img_cfg["cutout_layer"], pixscale, size
            )
            try:
                data = fetch_bytes(url, img_cfg["user_agent"], img_cfg["request_timeout_s"])
            except OSError as err:
                return f"download error: {err}"
            finally:
                time.sleep(img_cfg["request_interval_s"])
            path.write_bytes(data)
        try:
            decode_cutout(path.read_bytes(), size)
        except ValueError as err:
            return f"invalid: {err}"
        return "ok"

    rows = list(chosen.itertuples())
    with ThreadPoolExecutor(max_workers=img_cfg["download_workers"]) as pool:
        status = list(tqdm(pool.map(fetch_galaxy_image, rows), total=len(rows), desc="images"))
    manifest = pd.DataFrame(
        {
            "manga_id": chosen["MANGAID"].str.strip(),
            "mask_file": chosen["file_name"].str.strip(),
            "ra": chosen["ra"],
            "dec": chosen["dec"],
            "n_spiral_volunteers": chosen["n_spiral_volunteers"],
            "n_bar_volunteers": chosen["n_bar_volunteers"],
            "status": status,
        }
    )
    manifest.to_csv(out_dir / CUTOUT_MANIFEST, index=False)
    ok = int((manifest["status"] == "ok").sum())
    print(f'{ok} of {len(manifest)} images usable (pixel scale {pixscale}"/px)')
    return 0


if __name__ == "__main__":
    sys.exit(main())
