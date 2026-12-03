"""
06_make_video.py

Build a side-by-side playback video from a captured trial:
    [ cam0 frame N | cam1 frame N ]  at 30 fps.

Since capture is at e.g. 300 Hz and playback is at 30 fps, the video
plays back at 10x slow motion - which is what you usually want for
high-speed footage.

By default reads <project>/data/<latest-trial>/raw/*.npy, demosaics
on-the-fly (Bayer -> BGR), concatenates the two cameras horizontally,
and writes <trial>/sync_sbs.mp4.

Run:
    python code/06_make_video.py
    python code/06_make_video.py --trial 2026-05-21_13-42-09
    python code/06_make_video.py --fps 60                 # faster playback
    python code/06_make_video.py --from-png               # use PNGs (must
                                                       #  have run 05_npy_to_png.py)
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

try:
    import cv2
except ImportError:
    print("[FATAL] OpenCV required. pip install opencv-python")
    sys.exit(1)

# Match the Bayer pattern in 03_capture.py (BayerRG8 on wire).
# OpenCV's Bayer-code names are offset one row/col from GenICam's, so a
# GenICam BayerRG8 stream must be demosaiced with COLOR_BAYER_BG2BGR.
# (RG2BGR swaps Red/Blue -> blue cast, yellow<->blue.) See 05_npy_to_png.py.
BAYER_CODE = cv2.COLOR_BAYER_BG2BGR


def enhance_bgr(bgr: np.ndarray, gamma: float, clahe: bool,
                wb_red: float = 1.0, wb_blue: float = 1.0,
                highlight: float = 0.0, highlight_knee: int = 192
                ) -> np.ndarray:
    """Host-side WB + gamma + highlight compression + optional CLAHE.
    Same pipeline as 05_npy_to_png.py.enhance_bgr."""
    if abs(wb_red - 1.0) > 1e-3 or abs(wb_blue - 1.0) > 1e-3:
        out = bgr.astype(np.float32)
        out[:, :, 0] *= wb_blue
        out[:, :, 2] *= wb_red
        bgr = np.clip(out, 0, 255).astype(np.uint8)
    if gamma is not None and abs(gamma - 1.0) > 1e-3:
        table = (255.0 * (np.arange(256) / 255.0) ** gamma).astype("uint8")
        bgr = cv2.LUT(bgr, table)
    if highlight is not None and highlight > 0:
        table = np.arange(256, dtype=np.float32)
        excess = np.maximum(table - highlight_knee, 0)
        table = table - excess * highlight
        bgr = cv2.LUT(bgr, np.clip(table, 0, 255).astype("uint8"))
    if clahe:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = cl.apply(l)
        bgr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return bgr

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_DATA_ROOT = os.path.join(_PROJECT_ROOT, "data")

FRAME_NUM_RE = re.compile(r"frame_(\d+)\.(?:npy|png)$")


def find_latest_trial() -> str:
    """Return the most-recently-modified trial folder under data/, skipping
    data/legacy/ and folders without a raw/ subdir."""
    if not os.path.isdir(_DATA_ROOT):
        raise SystemExit(f"[FATAL] no data folder at {_DATA_ROOT}")
    candidates = []
    for entry in os.listdir(_DATA_ROOT):
        full = os.path.join(_DATA_ROOT, entry)
        if not os.path.isdir(full) or entry == "legacy":
            continue
        if not os.path.isdir(os.path.join(full, "raw")):
            continue
        candidates.append((os.path.getmtime(full), full))
    if not candidates:
        raise SystemExit(f"[FATAL] no trial folders with raw/ under {_DATA_ROOT}")
    candidates.sort()
    return candidates[-1][1]


def resolve_trial_dir(trial_arg: str) -> str:
    if os.path.isabs(trial_arg) and os.path.isdir(trial_arg):
        return trial_arg
    here = os.path.join(_DATA_ROOT, trial_arg)
    if os.path.isdir(here):
        return here
    if os.path.isdir(trial_arg):
        return os.path.abspath(trial_arg)
    raise SystemExit(f"[FATAL] could not resolve trial {trial_arg!r}")


def index_files(folder: str, ext: str) -> dict:
    """Map {frame_index: filepath} for cam0 and cam1 separately.
    Returns {0: {idx: path, ...}, 1: {idx: path, ...}}."""
    out = {0: {}, 1: {}}
    for path in sorted(glob.glob(os.path.join(folder, f"*.{ext}"))):
        name = os.path.basename(path)
        if name.startswith("cam0_"):
            cam = 0
        elif name.startswith("cam1_"):
            cam = 1
        else:
            continue
        m = FRAME_NUM_RE.search(name)
        if not m:
            continue
        out[cam][int(m.group(1))] = path
    return out


def load_bgr(path: str, from_png: bool) -> np.ndarray:
    """Return a HxWx3 uint8 BGR image."""
    if from_png:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cv2.imread returned None for {path}")
        return img
    arr = np.load(path)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, BAYER_CODE)
    return arr  # already 3-channel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", default=None,
                    help="trial folder under data/, or absolute path. "
                         "Default: most recent.")
    ap.add_argument("--from-png", action="store_true",
                    help="read png/ instead of raw/ (skip demosaic; faster "
                         "if 05_npy_to_png.py was already run).")
    ap.add_argument("--fps", type=float, default=30.0,
                    help="playback frame rate (default 30).")
    ap.add_argument("--out", default=None,
                    help="output filename (default: <trial>/sync_sbs.mp4).")
    ap.add_argument("--codec", default="mp4v",
                    help="fourcc for cv2.VideoWriter (mp4v, avc1, MJPG). "
                         "mp4v is the most portable on macOS.")
    ap.add_argument("--shift", type=int, default=0,
                    help="Trigger-period misalignment correction. "
                         "Positive: drop the first N frames of cam1 (cam1 "
                         "started earlier). Negative: drop the first |N| "
                         "frames of cam0. Use the value suggested by "
                         "04_check_sync.py's [startup] block.")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="gamma correction; <1.0 brightens shadows "
                         "(0.5 = sqrt, strong lift; 0.7 = mild).")
    ap.add_argument("--clahe", action="store_true",
                    help="Apply CLAHE on L channel for strong local "
                         "shadow boost. Amplifies noise - careful at high Gain.")
    ap.add_argument("--wb-red", type=float, default=1.0,
                    help="Host-side red-channel multiplier (replaces the "
                         "camera-side BAL_RATIO_RED, which is bypassed when "
                         "IspEnable=False). 1.0 = no change.")
    ap.add_argument("--wb-blue", type=float, default=1.0,
                    help="Host-side blue-channel multiplier. 1.0 = no change.")
    ap.add_argument("--highlight", type=float, default=0.0,
                    help="Highlight compression strength 0..1 (0=off). "
                         "Try 0.5 to tame blown-out bright bands.")
    ap.add_argument("--highlight-knee", type=int, default=192,
                    help="Pixel value where highlight compression starts.")
    args = ap.parse_args()

    trial_dir = resolve_trial_dir(args.trial) if args.trial else find_latest_trial()
    src_subdir = "png" if args.from_png else "raw"
    src_ext = "png" if args.from_png else "npy"
    src_dir = os.path.join(trial_dir, src_subdir)
    if not os.path.isdir(src_dir):
        raise SystemExit(f"[FATAL] no {src_subdir}/ in {trial_dir}")

    files = index_files(src_dir, src_ext)

    # Build the pairing list as [(idx0, idx1), ...].
    # With shift=0 we pair (k, k) for every k present in both cameras.
    # With shift>0 (cam1 started earlier) we pair (k, k + shift).
    # With shift<0 (cam0 started earlier) we pair (k + |shift|, k).
    if args.shift >= 0:
        pairs = [(k, k + args.shift)
                 for k in sorted(files[0])
                 if (k + args.shift) in files[1]]
    else:
        s = -args.shift
        pairs = [(k + s, k)
                 for k in sorted(files[1])
                 if (k + s) in files[0]]
    if not pairs:
        raise SystemExit(
            f"[FATAL] no paired (cam0, cam1) frames in {src_dir} "
            f"with --shift {args.shift}")

    out_path = args.out or os.path.join(trial_dir, "sync_sbs.mp4")

    # Load first pair to know the frame size.
    first_idx0, first_idx1 = pairs[0]
    f0 = load_bgr(files[0][first_idx0], args.from_png)
    f1 = load_bgr(files[1][first_idx1], args.from_png)
    if f0.shape != f1.shape:
        raise SystemExit(
            f"[FATAL] cam0 shape {f0.shape} != cam1 shape {f1.shape}; "
            f"can't side-by-side different ROIs.")
    h, w = f0.shape[:2]
    sbs_size = (w * 2, h)

    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    writer = cv2.VideoWriter(out_path, fourcc, args.fps, sbs_size)
    if not writer.isOpened():
        raise SystemExit(
            f"[FATAL] cv2.VideoWriter failed to open {out_path} with "
            f"codec {args.codec!r}. Try --codec MJPG (writes .avi).")

    print(f"[trial]  {trial_dir}")
    print(f"[source] {src_subdir}/  ({len(pairs)} paired frames)")
    print(f"[shift]  {args.shift:+d} trigger periods")
    print(f"[output] {out_path}  @ {args.fps} fps  size={sbs_size}  codec={args.codec}")

    print(f"[enhance] wb_red={args.wb_red}  wb_blue={args.wb_blue}  "
          f"gamma={args.gamma}  highlight={args.highlight}@{args.highlight_knee}  "
          f"clahe={args.clahe}")
    try:
        for n, (idx0, idx1) in enumerate(pairs):
            f0 = load_bgr(files[0][idx0], args.from_png)
            f1 = load_bgr(files[1][idx1], args.from_png)
            f0 = enhance_bgr(f0, args.gamma, args.clahe, args.wb_red,
                             args.wb_blue, args.highlight, args.highlight_knee)
            f1 = enhance_bgr(f1, args.gamma, args.clahe, args.wb_red,
                             args.wb_blue, args.highlight, args.highlight_knee)
            sbs = np.hstack([f0, f1])
            writer.write(sbs)
            if n % 100 == 0 or n == len(pairs) - 1:
                print(f"  [{n + 1}/{len(pairs)}] cam0[{idx0:06d}] + cam1[{idx1:06d}]")
    finally:
        writer.release()

    print(f"[done] {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
