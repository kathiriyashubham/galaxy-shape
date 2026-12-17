"""Label Galaxy Zoo galaxies and download the unseen and control cutouts.

Usage (from the project root):
    python scripts/fetch_unseen_galaxies.py [--config configs/classify.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from galaxy_ai.config import DEFAULT_CONFIG, load_config
from galaxy_ai.data.galaxy10 import IMAGES_FILE, find_duplicate_groups, load_metadata
from galaxy_ai.data.splits import load_split
from galaxy_ai.data.unseen import (
    CUTOUT_MANIFEST,
    UNLABELLED,
    assign_galaxy10_labels,
    cutout_url,
    decode_cutout,
    fetch_bytes,
    nearest_separation_arcsec,
)
from galaxy_ai.download import download_verified


def check_vote_labels(
    cat_labels: np.ndarray, meta: pd.DataFrame, split_of: pd.Series, class_names: list[str]
) -> dict:
    """Agreement of rule labels with real Galaxy10 labels, per split and per rule class."""
    rows = meta[meta["cat_idx"] >= 0].copy()
    rows["rule"] = cat_labels[rows["cat_idx"]]
    rows["split"] = split_of.reindex(rows["index"]).fillna("dropped").to_numpy()
    out: dict = {"matched_galaxy10_images": len(rows), "per_split": {}}
    for split, g in rows.groupby("split"):
        lab = g[g["rule"] != UNLABELLED]
        out["per_split"][split] = {
            "n": len(g),
            "coverage": float(len(lab) / len(g)),
            "agreement": float((lab["rule"] == lab["label"]).mean()) if len(lab) else None,
        }
    lab = rows[(rows["rule"] != UNLABELLED) & (rows["split"] != "dropped")]
    out["precision_per_rule_class"] = {
        name: {
            "n": int((lab["rule"] == k).sum()),
            "precision": float((lab.loc[lab["rule"] == k, "label"] == k).mean())
            if (lab["rule"] == k).any()
            else None,
        }
        for k, name in enumerate(class_names)
    }
    return out


def download_cutout_set(rows: pd.DataFrame, set_dir: Path, ucfg: dict, size: int) -> pd.DataFrame:
    """Download cutouts for ``rows`` (name, ra, dec, pxscale, label); write manifest and npy."""
    cut_dir = set_dir / "cutouts"
    cut_dir.mkdir(parents=True, exist_ok=True)

    def fetch_galaxy_cutout(r: tuple) -> str:
        path = cut_dir / f"{r.name}.jpg"
        if not path.exists():
            url = cutout_url(ucfg["cutout_url"], r.ra, r.dec, ucfg["cutout_layer"], r.pxscale, size)
            try:
                data = fetch_bytes(url, ucfg["user_agent"], ucfg["request_timeout_s"])
            except OSError as err:  # URLError, timeouts, dropped connections
                return f"download error: {err}"
            finally:
                time.sleep(ucfg["request_interval_s"])
            path.write_bytes(data)
        try:
            decode_cutout(path.read_bytes(), size)
        except ValueError as err:
            return f"invalid: {err}"
        return "ok"

    with ThreadPoolExecutor(max_workers=ucfg["download_workers"]) as pool:
        status = list(
            tqdm(
                pool.map(fetch_galaxy_cutout, rows.itertuples()), total=len(rows), desc=set_dir.name
            )
        )
    manifest = rows.assign(status=status, file=[f"cutouts/{n}.jpg" for n in rows["name"]])
    manifest.to_csv(set_dir / CUTOUT_MANIFEST, index=False)
    ok = manifest[manifest["status"] == "ok"]
    images = np.lib.format.open_memmap(
        set_dir / IMAGES_FILE, mode="w+", dtype=np.uint8, shape=(len(ok), size, size, 3)
    )
    for i, f in enumerate(ok["file"]):
        images[i] = decode_cutout((set_dir / f).read_bytes(), size)
    images.flush()
    print(f"{set_dir.name}: {len(ok)} of {len(manifest)} cutouts usable")
    return manifest


def sample_per_class(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to ``n`` random rows per ``label``."""
    picks = [g.sample(min(n, len(g)), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(picks).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    cfg = load_config(args.config)
    ucfg, ds = cfg["unseen"], cfg["dataset"]
    class_names = ds["class_names"]
    out_dir = Path(cfg["paths"]["unseen_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    cat_path = Path(cfg["paths"]["unseen_catalogue"])
    download_verified(ucfg["catalogue_url"], cat_path, ucfg["catalogue_md5"], "md5")
    cat = pd.read_csv(cat_path)
    cat_labels = assign_galaxy10_labels(
        cat, class_names, ucfg["label_threshold"], ucfg["min_votes"]
    )

    meta = load_metadata(cfg["paths"]["processed_dir"])
    sep, idx = nearest_separation_arcsec(
        meta["ra"].to_numpy(), meta["dec"].to_numpy(), cat["ra"].to_numpy(), cat["dec"].to_numpy()
    )
    meta["cat_idx"] = np.where(sep < ucfg["match_radius_arcsec"], idx, -1)
    split_of = pd.concat(
        [
            load_split(cfg["paths"]["splits_dir"], s)[["index"]].assign(split=s)
            for s in ("train", "val", "test")
        ]
    ).set_index("index")["split"]
    check = check_vote_labels(cat_labels, meta, split_of, class_names)

    to_g10, _ = nearest_separation_arcsec(
        cat["ra"].to_numpy(), cat["dec"].to_numpy(), meta["ra"].to_numpy(), meta["dec"].to_numpy()
    )
    cand = cat.assign(label=cat_labels, sep_to_galaxy10_arcsec=to_g10)
    cand = cand[
        (cand["label"] != UNLABELLED)
        & (cand["sep_to_galaxy10_arcsec"] > ds["duplicate_radius_arcsec"])
        & (cand["petro_th90"] <= ucfg["max_petro_th90_arcsec"])
    ]
    groups = find_duplicate_groups(
        cand["ra"].to_numpy(), cand["dec"].to_numpy(), ds["duplicate_radius_arcsec"]
    )
    cand = cand[~pd.Series(groups).duplicated().to_numpy()]
    check["unseen_candidates_per_class"] = {
        name: int((cand["label"] == k).sum()) for k, name in enumerate(class_names)
    }
    picked = sample_per_class(cand, ucfg["unseen_per_class"], cfg["seed"])
    unseen = pd.DataFrame(
        {
            "name": picked["iauname"],
            "ra": picked["ra"],
            "dec": picked["dec"],
            "pxscale": ucfg["pixscale"],
            "label": picked["label"],
            "votes": picked["smooth-or-featured_total-votes"],
            "sep_to_galaxy10_arcsec": picked["sep_to_galaxy10_arcsec"],
        }
    )

    def galaxy10_cutout_rows(split: str, per_class: int) -> pd.DataFrame:
        picked = sample_per_class(
            load_split(cfg["paths"]["splits_dir"], split), per_class, cfg["seed"]
        )
        picked = picked.merge(meta[["index", "ra", "dec", "pxscale"]], on="index")
        picked = picked.assign(name=[f"g10_{i}" for i in picked["index"]])
        return picked[["name", "index", "ra", "dec", "pxscale", "label"]]

    control = galaxy10_cutout_rows("test", ucfg["control_per_class"])
    val_control = galaxy10_cutout_rows("val", ucfg["val_control_per_class"])

    (out_dir / "label_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    size = ds["image_size"]
    download_cutout_set(control, out_dir / "control", ucfg, size)
    download_cutout_set(val_control, out_dir / "val_control", ucfg, size)
    download_cutout_set(unseen, out_dir / "unseen", ucfg, size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
