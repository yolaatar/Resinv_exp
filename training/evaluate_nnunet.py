#!/usr/bin/env python3
"""
Run nnUNet inference on TEM test images at multiple pixel sizes.

Each image is resampled (up or down) to each target pixel size, segmented,
then the multi-class output (0=bg, 1=axon, 2=myelin) is split into separate PNGs.

Output structure (compatible with recompute_metrics.py):
  {output_dir}/{model_name}/{img_name}/predictions/
    {img_name}_px{px}um_seg-axon.png
    {img_name}_px{px}um_seg-myelin.png

If no subject_split.json is found, all images in the dataset are used.

Canonical resampling (--canonical-px): the usual practical fallback for a model trained at one
pixel size. After an image has been resampled to a target pixel size (simulating an acquisition
at that size), it is resampled again to the canonical (training) pixel size, segmented there, and
the prediction is mapped back to the target-pixel-size grid with nearest neighbour. Output files
and shapes are identical to the default mode, so recompute_metrics.py scores both the same way.

Metadata error (--canonical-px-error k): canonical resampling trusts the image's pixel size. With
k != 1 the pixel size it is told is k times the true one (k = 1.2: metadata 20% too large), so the
image is resampled by the wrong factor and the model sees objects as if at canonical / k.

Every run writes {img_name}/timing.csv: for each pixel size, the input size, the size actually
segmented and the wall-clock seconds for resampling + inference (nnUNet's file-based predictor,
so I/O is included equally in both modes).

Usage (on cluster):
  source ~/resinv_exp/venv_resinv/bin/activate
  export nnUNet_results=~/duke/temp/yolaatar/nnunet_resinv/nnUNet_results

  # TEM1 test split
  CUDA_VISIBLE_DEVICES=1 python evaluate_nnunet.py \\
    --model-dir ${nnUNet_results}/Dataset001_TEM_witness/nnUNetTrainer__nnUNetPlans__2d \\
    --model-name witness \\
    --data-dir ~/duke/temp/yolaatar/resinv_exp/data/TEM1 \\
    --output-dir ~/duke/temp/yolaatar/resinv_exp/results_nnunet \\
    --gpu-id 0

  # TEM2 (all images, upsampling at fine resolutions)
  CUDA_VISIBLE_DEVICES=1 python evaluate_nnunet.py \\
    --model-dir ${nnUNet_results}/Dataset001_TEM_witness/nnUNetTrainer__nnUNetPlans__2d \\
    --model-name witness \\
    --data-dir ~/duke/temp/yolaatar/resinv_exp/data/TEM2 \\
    --original-px 0.00493 \\
    --output-dir ~/duke/temp/yolaatar/resinv_exp/results_nnunet_tem2 \\
    --gpu-id 0

Tested with: nnunetv2==2.2.1
"""

import argparse
import os
import csv
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.transform import resize

Image.MAX_IMAGE_PIXELS = None

# 22 pixel sizes: original 16 + upsampling extrapolation (1–2 nm) + coarse extrapolation (20–50 nm)
PX_SIZES = [
    # upsampling extrapolation
    0.001, 0.0015, 0.002,
    # original 16 sizes (2.36–16 nm)
    0.00236, 0.0027058, 0.0032614, 0.003931, 0.004738, 0.00493,
    0.0057108, 0.0068833, 0.0082966, 0.01, 0.0108148, 0.0116961,
    0.0126491, 0.0136798, 0.0147945, 0.016,
    # coarse extrapolation
    0.020, 0.030, 0.050,
]

# Fallback label map, only used if dataset.json can't be read
DEFAULT_LABEL_MAP = {1: "axon", 2: "myelin"}

# Labels present in some models' dataset.json that we don't want written out
# as prediction PNGs (not consumed downstream)
LABEL_SKIP = {"nuclei", "process"}


def load_label_map(model_dir: Path) -> dict[int, str]:
    """Build {class_id: label_name} from the model's own dataset.json."""
    dataset_json = model_dir / "dataset.json"
    if not dataset_json.exists():
        print(f"WARNING: {dataset_json} not found, falling back to {DEFAULT_LABEL_MAP}")
        return DEFAULT_LABEL_MAP
    labels = json.loads(dataset_json.read_text())["labels"]
    return {v: k for k, v in labels.items() if k != "background" and k not in LABEL_SKIP}


def resample(img: np.ndarray, scale: float) -> np.ndarray:
    """Resample image by scale factor. scale<1 = downsample, scale>1 = upsample."""
    new_h = max(1, round(img.shape[0] * scale))
    new_w = max(1, round(img.shape[1] * scale))
    anti_alias = scale < 1
    out = resize(img, (new_h, new_w), order=3, preserve_range=True, anti_aliasing=anti_alias)
    return out.astype(np.uint8)


def px_tag(px: float) -> str:
    return f"px{px:.7g}um"


def load_original_px(img_path: Path, fallback: float) -> float:
    """Native pixel size for one image: read from a BIDS sidecar JSON
    ("PixelSize" field) if present, otherwise fall back to the dataset-wide
    --original-px value. Needed for datasets like TEM3 that mix multiple
    native pixel sizes across images. Tries two sidecar naming conventions
    seen in the wild: one JSON per image (same stem, .json extension) and
    one JSON per subject (e.g. sub-78_TEM.json covering all of sub-78's
    samples)."""
    subject = img_path.stem.split("_")[0]
    suffix = img_path.stem.split("_")[-1]  # e.g. "TEM"
    candidates = [
        img_path.with_suffix(".json"),
        img_path.parent / f"{subject}_{suffix}.json",
    ]
    for sidecar in candidates:
        if sidecar.exists():
            try:
                return float(json.loads(sidecar.read_text())["PixelSize"][0])
            except (KeyError, IndexError, ValueError, json.JSONDecodeError) as e:
                print(f"WARNING: couldn't read PixelSize from {sidecar} ({e}), trying next candidate")
    print(f"WARNING: no pixel-size sidecar found for {img_path.name} (tried {[str(c) for c in candidates]}), using fallback {fallback}")
    return fallback


def find_images(data_dir: Path, split_path: Path | None) -> list[Path]:
    try:
        split_exists = split_path is not None and split_path.exists()
    except PermissionError:
        split_exists = False
    if split_exists:
        split = json.loads(split_path.read_text())
        subjects = split["test_subjects"]
        print(f"Using test split ({len(subjects)} subjects) from {split_path.name}")
    else:
        subjects = [d.name for d in sorted(data_dir.iterdir())
                    if d.is_dir() and d.name != "derivatives"]
        print(f"No split file found — using all {len(subjects)} subjects")

    images = []
    for subject in subjects:
        micr = data_dir / subject / "micr"
        if not micr.exists():
            continue
        for p in sorted(micr.glob("*.png")) + sorted(micr.glob("*.tif")):
            if "_seg-" not in p.name:
                images.append(p)
    return images


def predict(predictor, img_arr: np.ndarray) -> np.ndarray:
    """
    img_arr: (H, W) uint8 grayscale at target pixel size.
    Returns (H, W) integer seg map with values 0/1/2.

    predict_single_npy_array in v2.2.1 always writes to disk (no return mode),
    so we use predict_from_files with a temp directory instead.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        inp_dir = Path(tmpdir) / "inp"
        out_dir = Path(tmpdir) / "out"
        inp_dir.mkdir()
        out_dir.mkdir()

        Image.fromarray(img_arr).save(inp_dir / "case_0000.png")

        predictor.predict_from_files(
            [[str(inp_dir / "case_0000.png")]],
            [str(out_dir / "case")],
            save_probabilities=False,
            overwrite=True,
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
        )

        seg = np.array(Image.open(out_dir / "case.png").convert("L"))
    return seg


def use_reflect_padding():
    """Pad inputs smaller than the patch by mirroring instead of zeros, as the ReflectPad trainers saw in training.

    nnUNetPredictor pads with pad_nd_image(..., 'constant', {'value': 0}); only the padded values change here, the
    slicer that crops the prediction back is the stock one. Done in numpy, because torch's reflect padding refuses
    pads wider than the image (small coarse inputs)."""
    import nnunetv2.inference.predict_from_raw_data as pfr
    stock = pfr.pad_nd_image

    def pad(image, new_shape=None, mode="constant", kwargs=None, return_slicer=False, shape_must_be_divisible_by=None):
        padded, slicer = stock(image, new_shape, "constant", {"value": 0}, True, shape_must_be_divisible_by)
        widths = [(s.start or 0, n - (s.stop if s.stop is not None else n)) for s, n in zip(slicer, padded.shape)]
        if any(w != (0, 0) for w in widths):
            arr = image.cpu().numpy() if torch.is_tensor(image) else np.asarray(image)
            for ax, w in enumerate(widths):
                if w != (0, 0):
                    width = [(0, 0)] * arr.ndim
                    width[ax] = w
                    arr = np.pad(arr, width, mode="reflect" if arr.shape[ax] > 1 else "edge")
            padded = torch.from_numpy(np.ascontiguousarray(arr)).to(image.device, image.dtype) if torch.is_tensor(image) else arr
        return (padded, slicer) if return_slicer else padded

    pfr.pad_nd_image = pad
    print("Inference padding: reflect")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Trainer output dir (contains fold_0/ and plans.json)")
    parser.add_argument("--model-name", type=str, required=True,
                        help="Name for this model (subdirectory in output-dir)")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Dataset root (BIDS structure)")
    parser.add_argument("--output-dir", type=Path, default=Path("./results_nnunet"))
    parser.add_argument("--split-file", type=Path, default=None,
                        help="subject_split.json (default: {data-dir}/subject_split.json)")
    parser.add_argument("--px-sizes", type=float, nargs="+", default=PX_SIZES,
                        help="Pixel sizes in μm/px to evaluate")
    parser.add_argument("--original-px", type=float, default=0.00236,
                        help="Native pixel size of the dataset (μm/px)")
    parser.add_argument("--checkpoint", type=str, default="checkpoint_best.pth")
    parser.add_argument("--fold", type=str, default="0",
                        help="Fold to load (e.g. 0, 1, or 'all' for fold_all models)")
    parser.add_argument("--gpu-id", type=int, default=0,
                        help="CUDA device index (0 = first visible GPU per CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--images", type=str, nargs="*", default=None,
                        help="Specific image stems to evaluate")
    parser.add_argument("--subjects", type=str, nargs="*", default=None,
                        help="Only evaluate images from these subjects (e.g. sub-370 sub-372)")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Cap number of images evaluated (random sample, seed=42)")
    parser.add_argument("--gt-only", action="store_true",
                        help="Skip images with no GT mask in derivatives/labels/")
    parser.add_argument("--canonical-px", type=float, default=None,
                        help="Canonical-resampling baseline: resample each target-pixel-size image to "
                             "this pixel size (um/px) before inference, map the prediction back")
    parser.add_argument("--canonical-px-error", type=float, default=1.0,
                        help="With --canonical-px: the pixel size canonical resampling is told is this "
                             "factor times the true one (simulated metadata error)")
    args = parser.parse_args()

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    if os.environ.get("RESINV_PAD_MODE") == "reflect":
        use_reflect_padding()

    device = torch.device("cuda", args.gpu_id)
    split_path = args.split_file if args.split_file else (args.data_dir / "subject_split.json")

    print(f"Loading model: {args.model_dir}")
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    fold = "all" if args.fold == "all" else int(args.fold)
    predictor.initialize_from_trained_model_folder(
        str(args.model_dir),
        use_folds=(fold,),
        checkpoint_name=args.checkpoint,
    )
    print("Model loaded.")

    label_map = load_label_map(args.model_dir)
    print(f"Label map : {label_map}")

    images = find_images(args.data_dir, split_path)
    if args.images:
        images = [p for p in images if p.stem in args.images]
    if args.subjects:
        images = [p for p in images if p.stem.split("_")[0] in args.subjects]
    if args.gt_only:
        def has_gt(p: Path) -> bool:
            subject = p.parent.parent.name
            gt_dir = args.data_dir / "derivatives" / "labels" / subject / "micr"
            return any(gt_dir.glob(f"{p.stem}_seg-*.png"))
        before = len(images)
        images = [p for p in images if has_gt(p)]
        print(f"GT filter: {before} -> {len(images)} images with GT masks")

    if args.max_images and len(images) > args.max_images:
        random.seed(42)
        images = sorted(random.sample(images, args.max_images))

    print(f"\nModel     : {args.model_name}")
    print(f"Images    : {len(images)}")
    print(f"Native px : {args.original_px} μm/px (fallback; per-image sidecar JSON used when present)")
    print(f"Px sizes  : {args.px_sizes}")
    print(f"Canonical : {args.canonical_px if args.canonical_px else 'off'}"
          + (f" (told pixel size x{args.canonical_px_error:g})" if args.canonical_px and args.canonical_px_error != 1 else ""))
    print(f"Output    : {args.output_dir}")

    for img_path in images:
        img_name = img_path.stem
        out_dir = args.output_dir / args.model_name / img_name / "predictions"

        if out_dir.exists() and all(
            (out_dir / f"{img_name}_{px_tag(px)}_seg-axon.png").exists()
            for px in args.px_sizes
        ):
            print(f"\n[{img_name}] skipped (already done)")
            continue

        original_px = load_original_px(img_path, args.original_px)
        print(f"\n[{img_name}]  native px: {original_px} μm/px")
        img_orig = np.array(Image.open(img_path).convert("L"))
        out_dir.mkdir(parents=True, exist_ok=True)

        timing_rows = []
        for px in args.px_sizes:
            scale = original_px / px
            img_resampled = img_orig if abs(scale - 1.0) < 1e-4 else resample(img_orig, scale)

            t0 = time.perf_counter()
            if args.canonical_px:
                # Resample the target-size image to the canonical size, segment there, and map the
                # labels back to the target-size grid (nearest neighbour keeps them integer).
                c_scale = px * args.canonical_px_error / args.canonical_px
                img_input = img_resampled if abs(c_scale - 1.0) < 1e-4 else resample(img_resampled, c_scale)
                seg_c = predict(predictor, img_input)
                seg = seg_c if seg_c.shape == img_resampled.shape else resize(
                    seg_c, img_resampled.shape, order=0, preserve_range=True, anti_aliasing=False
                ).astype(np.uint8)
            else:
                img_input = img_resampled
                seg = predict(predictor, img_input)
            seconds = time.perf_counter() - t0
            tag = px_tag(px)

            for class_id, label in label_map.items():
                mask = (seg == class_id).astype(np.uint8) * 255
                Image.fromarray(mask).save(out_dir / f"{img_name}_{tag}_seg-{label}.png")

            timing_rows.append({"pixel_size_um": px,
                                "input_w": img_resampled.shape[1], "input_h": img_resampled.shape[0],
                                "segmented_w": img_input.shape[1], "segmented_h": img_input.shape[0],
                                "seconds": round(seconds, 3)})
            arrow = "up" if scale > 1 else ("=" if abs(scale - 1.0) < 1e-4 else "down")
            via = f" -> segmented at {img_input.shape[1]}x{img_input.shape[0]}" if args.canonical_px else ""
            print(f"  {px:.7g} μm/px  {img_resampled.shape[1]}x{img_resampled.shape[0]}  [{arrow}]{via}  {seconds:.1f}s")

        with open(out_dir.parent / "timing.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(timing_rows[0]))
            writer.writeheader()
            writer.writerows(timing_rows)

    print("\nDone.")


if __name__ == "__main__":
    main()
