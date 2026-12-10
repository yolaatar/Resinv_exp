#!/usr/bin/env python3
"""
Build a multires_fine variant whose coarse training data also contains images large enough to fill the patch.

Why: in multires_fine every 10 and 16 nm training copy is smaller than the 768 x 1152 patch (TEM1 at 16 nm is
555 x 337 px), so coarse tissue is only ever seen inside zero padding. Large coarse test inputs (TEM1 mosaics,
full 4675 px TEM2 release images) then collapse beyond 10 nm while small ones (single images, tiles) hold.

What it writes (on top of a hardlinked copy of every case of the source dataset, e.g. Dataset110):
  mosaics    for each training subject, --mosaics-per-subject mosaics of 3 x 3 native images of that subject
             (8 images + 1 repeated, each tile randomly flipped, a different order per mosaic), downsampled to
             each --mosaic-px with the same functions as prepare_dataset_paper.py. At 16 nm a mosaic is
             1665 x 1011 px, so a patch can be filled with coarse tissue. Labels are stitched the same way.
  pad crops  (--crop-px, optional) one crop per source image and per listed pixel size, smaller than the patch
             on both sides (width 555-1100, height 337-740 px, the range of the padded coarse copies), cut from
             the source dataset's own case at that size, so padding stops being a cue for coarse pixel sizes.

Case IDs keep the subject first (sub_nyuMouse09_mosaic2_px0p016um, <image>_crop_px0p00236um), so
generate_splits_shared.py puts them with their subject. Every subject gets the same number of new image groups,
which leaves the subject-to-fold assignment unchanged (check splits_val_subjects.json against the source dataset).

Usage (on tassan):
    python prepare_mosaic_dataset.py --source ~/resinv_exp/nnunet_paper/nnUNet_raw/Dataset110_TEM1_multires_fine \
        --data-dir ~/resinv_exp/data/TEM1 --nnunet-raw ~/resinv_exp/nnunet_paper/nnUNet_raw \
        --dataset-id 113 --dataset-name Dataset113_TEM1_multires_fine_mosaic --mosaic-px 0.01 0.016
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_dataset_paper import (downsample_image, downsample_label, find_gt, find_images, load_split,
                                   make_multiclass_label, px_tag, to_case_id)

Image.MAX_IMAGE_PIXELS = None
PATCH_HW = (768, 1152)
CROP_W, CROP_H = (555, 1100), (337, 740)


def link_source(source: Path, out: Path) -> int:
    n = 0
    for sub in ("imagesTr", "labelsTr"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for p in sorted((source / sub).glob("*.png")):
            dst = out / sub / p.name
            if not dst.exists():
                os.link(p, dst)
            n += sub == "imagesTr"
    return n


def save_case(out: Path, cid: str, img: np.ndarray, lab: np.ndarray):
    Image.fromarray(img).save(out / "imagesTr" / f"{cid}_0000.png")
    Image.fromarray(lab).save(out / "labelsTr" / f"{cid}.png")


def mosaics(args, out: Path, train_subjects: list[str], rng: random.Random) -> list[str]:
    written = []
    rows, cols = args.grid
    for subject in train_subjects:
        tiles = []
        for p in find_images(args.data_dir, [subject]):
            masks = [find_gt(args.data_dir, p.stem, lab) for lab in args.labels]
            if any(m is None for m in masks):
                continue
            img = np.array(Image.open(p).convert("L"))
            tiles.append((img, make_multiclass_label(masks, *img.shape)))
        shapes = {t[0].shape for t in tiles}
        if len(shapes) != 1:
            raise SystemExit(f"{subject}: images differ in size {shapes}, cannot stitch")
        if len(tiles) < 2:
            raise SystemExit(f"{subject}: {len(tiles)} labelled images, need at least 2 for a mosaic")
        for m in range(1, args.mosaics_per_subject + 1):
            order = list(range(len(tiles)))
            rng.shuffle(order)
            while len(order) < rows * cols:  # fill the grid with repeats of other images of the same subject
                order.append(rng.randrange(len(tiles)))
            order = order[: rows * cols]
            placed = []
            for k in order:
                img, lab = tiles[k]
                if rng.random() < 0.5:
                    img, lab = img[:, ::-1], lab[:, ::-1]
                if rng.random() < 0.5:
                    img, lab = img[::-1], lab[::-1]
                placed.append((img, lab))
            big_img = np.vstack([np.hstack([placed[r * cols + c][0] for c in range(cols)]) for r in range(rows)])
            big_lab = np.vstack([np.hstack([placed[r * cols + c][1] for c in range(cols)]) for r in range(rows)])
            for px in args.mosaic_px:
                scale = args.original_px / px
                img_out, lab_out = downsample_image(big_img, scale), downsample_label(big_lab, scale)
                h, w = img_out.shape
                if h < PATCH_HW[0] or w < PATCH_HW[1]:
                    raise SystemExit(f"mosaic at {px} um is {w} x {h}, smaller than the patch: enlarge --grid")
                cid = f"{subject.replace('-', '_')}_mosaic{m}_{px_tag(px)}"
                save_case(out, cid, img_out, lab_out)
                written.append(cid)
        print(f"  {subject}: {args.mosaics_per_subject} mosaics from {len(tiles)} images "
              f"({cols} x {rows} tiles of {tiles[0][0].shape[1]} x {tiles[0][0].shape[0]})")
    return written


def pad_crops(args, out: Path, train_subjects: list[str], rng: random.Random) -> list[str]:
    written = []
    for p in find_images(args.data_dir, train_subjects):
        base = to_case_id(p.stem)
        for px in args.crop_px:
            src = base if abs(px - args.original_px) < 1e-12 else to_case_id(p.stem, px)
            ip, lp = args.source / "imagesTr" / f"{src}_0000.png", args.source / "labelsTr" / f"{src}.png"
            if not ip.exists():
                continue
            img, lab = np.array(Image.open(ip)), np.array(Image.open(lp))
            h, w = img.shape
            cw, ch = min(rng.randint(*CROP_W), w), min(rng.randint(*CROP_H), h)
            y, x = rng.randint(0, h - ch), rng.randint(0, w - cw)
            cid = f"{base}_crop_{px_tag(px)}"
            save_case(out, cid, img[y:y + ch, x:x + cw], lab[y:y + ch, x:x + cw])
            written.append(cid)
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="raw dataset to extend (e.g. Dataset110)")
    ap.add_argument("--data-dir", type=Path, required=True, help="TEM1 BIDS folder (native images and masks)")
    ap.add_argument("--nnunet-raw", type=Path, required=True)
    ap.add_argument("--dataset-id", type=int, required=True)
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--original-px", type=float, default=0.00236)
    ap.add_argument("--mosaic-px", type=float, nargs="+", default=[0.01, 0.016])
    ap.add_argument("--mosaics-per-subject", type=int, default=4)
    ap.add_argument("--grid", type=int, nargs=2, default=[3, 3], metavar=("ROWS", "COLS"))
    ap.add_argument("--crop-px", type=float, nargs="*", default=[],
                    help="pixel sizes of the source dataset to add padded crops at (e.g. 0.00236 0.00118)")
    ap.add_argument("--labels", nargs="+", default=["axon", "myelin"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.dataset_name.startswith(f"Dataset{args.dataset_id:03d}_"):
        ap.error(f"--dataset-name must start with Dataset{args.dataset_id:03d}_")
    out = args.nnunet_raw / args.dataset_name
    if (out / "dataset.json").exists():
        print(f"{out} already prepared, skipping")
        return
    train_subjects, test_subjects = load_split(args.data_dir / "subject_split.json")
    source_json = json.loads((args.source / "dataset.json").read_text())
    if set(source_json["resinv"]["test_subjects"]) != set(test_subjects):
        raise SystemExit("source dataset was built with a different subject split")

    rng = random.Random(args.seed)
    n_source = link_source(args.source, out)
    print(f"Linked {n_source} cases from {args.source.name}")
    new_mosaics = mosaics(args, out, train_subjects, rng)
    new_crops = pad_crops(args, out, train_subjects, rng) if args.crop_px else []
    n_total = len(list((out / "imagesTr").glob("*_0000.png")))
    assert n_total == n_source + len(new_mosaics) + len(new_crops), "case count mismatch"
    print(f"Added {len(new_mosaics)} mosaic cases at {args.mosaic_px} um and {len(new_crops)} padded crops "
          f"at {args.crop_px} um: {n_total} cases")

    ds = dict(source_json)
    ds["numTraining"] = n_total
    ds["name"] = args.dataset_name
    ds["description"] = (f"{source_json['name']} plus single-subject {args.grid[1]} x {args.grid[0]} mosaics at "
                         f"{args.mosaic_px} um ({args.mosaics_per_subject} per subject)"
                         + (f" and padded crops at {args.crop_px} um" if args.crop_px else "")
                         + ". Built by prepare_mosaic_dataset.py.")
    ds["resinv"] = {**source_json["resinv"], "source_dataset": source_json["name"], "mosaic_px_um": args.mosaic_px,
                    "mosaics_per_subject": args.mosaics_per_subject, "mosaic_grid_rows_cols": args.grid,
                    "crop_px_um": args.crop_px, "crop_w_range": CROP_W, "crop_h_range": CROP_H, "seed": args.seed,
                    "n_mosaic_cases": len(new_mosaics), "n_crop_cases": len(new_crops)}
    (out / "dataset.json").write_text(json.dumps(ds, indent=2))
    print(f"Dataset ready: {out}")


if __name__ == "__main__":
    main()
