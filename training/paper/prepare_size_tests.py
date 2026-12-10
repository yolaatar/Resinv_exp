"""Build two BIDS-style test sets that separate image size from content (does padding act as a scale cue?).

    python prepare_size_tests.py --tem1 ~/resinv_exp/data/TEM1 --release-gt ~/resinv_exp/data/tem2_release_gt \
        --out-mosaic ~/resinv_exp/data/tem1_mosaic --out-tiles ~/resinv_exp/data/tem2_release_tiles

tem1_mosaic: the TEM1 test images (2.36 nm, 3762 x 2286) stitched 3 wide x 4 high into 2 mosaics of 12 images
  (11286 x 9144 px). At 21.3 nm a mosaic is still 1590 x 1013 px, larger than the 768 x 1152 training patch,
  whereas a single test image is 417 x 253 px there and reaches the network as a small image inside padding.
tem2_release_tiles: the 8 full annotated TEM2 release images (4.93 nm, 4675 x 4675) cut into a 3 x 3 grid of
  600 x 600 tiles (72 tiles), the size of the 21 ROIs of the TEM2 test set, so the same tissue is seen small.
Masks are cut or stitched exactly like the images; pixel-size sidecars are written per subject.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def sidecar(micr, subject, px_um):
    (micr / f"{subject}_TEM.json").write_text(json.dumps({"PixelSize": [px_um, px_um], "PixelSizeUnits": "um"}))


def mosaics(tem1, out, cols=3, rows=4):
    split = json.loads((tem1 / "subject_split.json").read_text())["test_subjects"]
    imgs = sorted(p for s in split for p in (tem1 / s / "micr").glob("*_TEM.png"))
    per = cols * rows
    for k in range(len(imgs) // per):
        group = imgs[k * per:(k + 1) * per]
        subject = f"sub-mosaic{k + 1}"
        stem = f"{subject}_sample-0001_TEM"
        tiles = {"img": [], "axon": [], "myelin": []}
        for p in group:
            s = p.stem.split("_")[0]
            lab = tem1 / "derivatives" / "labels" / s / "micr"
            tiles["img"].append(np.array(Image.open(p).convert("L")))
            for c in ("axon", "myelin"):
                tiles[c].append(np.array(Image.open(lab / f"{p.stem}_seg-{c}-manual.png").convert("L")))
        shapes = {t.shape for t in tiles["img"]}
        assert len(shapes) == 1, f"test images differ in size: {shapes}"
        def stitch(ts):
            return np.vstack([np.hstack(ts[r * cols:(r + 1) * cols]) for r in range(rows)])
        micr = out / subject / "micr"
        save(stitch(tiles["img"]), micr / f"{stem}.png")
        sidecar(micr, subject, 0.00236)
        for c in ("axon", "myelin"):
            save(stitch(tiles[c]), out / "derivatives" / "labels" / subject / "micr" / f"{stem}_seg-{c}-manual.png")
        print(f"{subject}: {stitch(tiles['img']).shape[1]}x{stitch(tiles['img']).shape[0]} from",
              ", ".join(p.stem.replace("_TEM", "") for p in group))


def tiles(release, out, size=600, grid=3, size_w=None, grid_x=None):
    """Tiles of size x size px on a grid x grid layout; size_w / grid_x give non-square tiles and layouts."""
    size_h, size_w = size, size_w or size
    grid_y, grid_x = grid, grid_x or grid
    for img in sorted(release.glob("sub-*/micr/*_TEM.png")):
        if "acq-roi" in img.name:  # the two sub-373C ROIs are already small
            continue
        subject = img.stem.split("_")[0]
        a = np.array(Image.open(img).convert("L"))
        lab = release / "derivatives" / "labels" / subject / "micr"
        masks = {c: np.array(Image.open(lab / f"{img.stem}_seg-{c}-manual.png")) for c in ("axon", "myelin")}
        h, w = a.shape
        ys = np.linspace(0, h - size_h, grid_y).astype(int)
        xs = np.linspace(0, w - size_w, grid_x).astype(int)
        micr = out / subject / "micr"
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                stem = img.stem.replace("_TEM", f"_tile-{i}{j}_TEM")
                save(a[y:y + size_h, x:x + size_w], micr / f"{stem}.png")
                for c, m in masks.items():
                    save(m[y:y + size_h, x:x + size_w], out / "derivatives" / "labels" / subject / "micr"
                         / f"{stem}_seg-{c}-manual.png")
        sidecar(micr, subject, 0.00493)
        print(f"{img.stem}: {grid_x * grid_y} tiles of {size_w} x {size_h} px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tem1", type=Path)
    ap.add_argument("--release-gt", type=Path, required=True)
    ap.add_argument("--out-mosaic", type=Path)
    ap.add_argument("--out-tiles", type=Path, required=True)
    # --tem1-fov: tiles with the field of view of a TEM1 image (3762 x 2286 px at 2.36 nm = 1801 x 1094 px at
    # 4.93 nm, 2 x 4 per image), which at every coarse pixel size have the size of the TEM1 training copies.
    ap.add_argument("--tem1-fov", action="store_true")
    args = ap.parse_args()
    if args.out_mosaic:
        mosaics(args.tem1, args.out_mosaic)
    if args.tem1_fov:
        tiles(args.release_gt, args.out_tiles, size=1094, grid=4, size_w=1801, grid_x=2)
    else:
        tiles(args.release_gt, args.out_tiles)


if __name__ == "__main__":
    main()
