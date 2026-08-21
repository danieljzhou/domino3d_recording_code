"""
05_npy_to_png.py

Offline batch converter: raw Bayer .npy files (written by
03_capture.py) -> color PNG files.

Trial layout this script expects:
    <project>/data/<trial>/raw/    <- input  .npy files
    <project>/data/<trial>/png/    <- output .png files

By default operates on the MOST RECENT trial under <project>/data/
(folder with the latest mtime), so the typical workflow is:

    python 03_capture.py   # captures into data/<new-trial>/raw/
    python 05_npy_to_png.py              # converts that same trial's raw/ -> png/

To target a specific trial:
    python 05_npy_to_png.py --trial 2026-05-21_13-42-09
    python 05_npy_to_png.py --trial /full/path/to/data/<trial>

Other flags:
    --keep-mono   skip Bayer demosaic, save grayscale PNGs
    --pattern P   glob to filter inputs within raw/ (default: '*.npy')
"""

import argparse
import glob
import os
import sys

import numpy as np

try:
    import cv2
except ImportError:
    print("[FATAL] OpenCV is required for demosaic + PNG write.")
    print("        pip install opencv-python")
    sys.exit(1)

# Match the Bayer pattern set in 03_capture.py (BayerRG8).
#
# NOTE: OpenCV's Bayer-code names are offset by one row/col from the
# GenICam/Spinnaker pixel-format names, so the OpenCV code is the
# diagonal opposite of the wire format. Using COLOR_BAYER_RG2BGR on a
# GenICam BayerRG8 stream swaps Red and Blue (very blue, yellow<->blue),
# which is the bug this constant previously had. Verified against the
# Spinnaker-demosaiced snapshots: BayerRG8 -> COLOR_BAYER_BG2BGR.
#
# If you change PixelFormat in the capture script, change this too
# (GenICam wire format -> OpenCV code):
#   BayerRG8 -> cv2.COLOR_BAYER_BG2BGR
#   BayerGB8 -> cv2.COLOR_BAYER_GR2BGR
#   BayerGR8 -> cv2.COLOR_BAYER_GB2BGR
#   BayerBG8 -> cv2.COLOR_BAYER_RG2BGR
BAYER_CODE = cv2.COLOR_BAYER_BG2BGR


def compute_gray_world_wb(npy_path: str) -> tuple:
    """Estimate (wb_red, wb_blue) from one frame using Gray World.

    Assumes the average pixel across the scene should be neutral gray
    (R == G == B). If a sensor response under white light gives the
    demosaiced image mean (R_m, G_m, B_m), the multipliers that drive
    R and B to match G are wb_red = G_m / R_m, wb_blue = G_m / B_m.

    Works well when the scene has mixed colors. Fails if one color
    dominates (e.g. only red dominoes filling the frame).
    """
    arr = np.load(npy_path)
    if arr.ndim != 2:
        bgr = arr
    else:
        bgr = cv2.cvtColor(arr, BAYER_CODE)
    b_mean = max(float(bgr[:, :, 0].mean()), 1.0)
    g_mean = max(float(bgr[:, :, 1].mean()), 1.0)
    r_mean = max(float(bgr[:, :, 2].mean()), 1.0)
    return g_mean / r_mean, g_mean / b_mean


def apply_wb_bgr(bgr: np.ndarray, wb_red: float, wb_blue: float) -> np.ndarray:
    """Host-side white balance. Multiplies R and B channels by the
    given ratios (Green = reference, not scaled). We do this in
    software because IspEnable=False on the camera bypasses the
    camera's own BalanceRatio writes, so raw Bayer output has no WB
    applied even when those nodes were set."""
    if abs(wb_red - 1.0) < 1e-3 and abs(wb_blue - 1.0) < 1e-3:
        return bgr
    # OpenCV BGR layout: index 0=B, 1=G, 2=R
    out = bgr.astype(np.float32)
    out[:, :, 0] *= wb_blue
    out[:, :, 2] *= wb_red
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance_bgr(bgr: np.ndarray, gamma: float, clahe: bool,
                wb_red: float = 1.0, wb_blue: float = 1.0,
                highlight: float = 0.0, highlight_knee: int = 192
                ) -> np.ndarray:
    """White balance + tone mapping + optional local enhancement.

    Order: WB -> gamma -> highlight compression -> CLAHE. Highlight
    compression is applied AFTER gamma so it acts as a final ceiling
    on bright pixels regardless of the gamma curve.

    - wb_red / wb_blue: per-channel multipliers (replace camera WB).
    - gamma < 1.0 brightens shadows.
    - highlight: 0..1 compression strength for pixels above `knee`.
      0 = no change. 1 = clip everything above knee to knee.
      Typical useful range: 0.3 - 0.7.
    - clahe: strong local contrast boost, amplifies noise.
    """
    bgr = apply_wb_bgr(bgr, wb_red, wb_blue)
    if gamma is not None and abs(gamma - 1.0) > 1e-3:
        table = (255.0 * (np.arange(256) / 255.0) ** gamma).astype("uint8")
        bgr = cv2.LUT(bgr, table)
    if highlight is not None and highlight > 0:
        table = np.arange(256, dtype=np.float32)
        excess = np.maximum(table - highlight_knee, 0)
        table = table - excess * highlight
        table = np.clip(table, 0, 255).astype("uint8")
        bgr = cv2.LUT(bgr, table)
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


def find_latest_trial() -> str:
    """Return the path of the most-recently-modified subfolder of data/
    that contains a raw/ directory. Skips data/legacy/ and anything that
    doesn't look like a trial folder."""
    if not os.path.isdir(_DATA_ROOT):
        raise SystemExit(f"[FATAL] no data folder at {_DATA_ROOT}")
    candidates = []
    for entry in os.listdir(_DATA_ROOT):
        full = os.path.join(_DATA_ROOT, entry)
        if not os.path.isdir(full):
            continue
        if entry == "legacy":
            continue
        if not os.path.isdir(os.path.join(full, "raw")):
            continue
        candidates.append((os.path.getmtime(full), full))
    if not candidates:
        raise SystemExit(f"[FATAL] no trial folders with raw/ inside {_DATA_ROOT}")
    candidates.sort()
    return candidates[-1][1]


def resolve_trial_dir(trial_arg: str) -> str:
    """--trial may be an absolute path, a relative path, or a bare folder
    name like '2026-05-21_13-42-09' that we look up under data/."""
    if os.path.isabs(trial_arg) and os.path.isdir(trial_arg):
        return trial_arg
    here = os.path.join(_DATA_ROOT, trial_arg)
    if os.path.isdir(here):
        return here
    if os.path.isdir(trial_arg):
        return os.path.abspath(trial_arg)
    raise SystemExit(f"[FATAL] could not resolve trial {trial_arg!r}")


def convert_one(npy_path: str, png_path: str, keep_mono: bool,
                gamma: float, clahe: bool,
                wb_red: float, wb_blue: float,
                highlight: float, highlight_knee: int) -> None:
    arr = np.load(npy_path)
    if arr.ndim != 2:
        out = arr  # already multi-channel
    elif keep_mono:
        out = arr
    else:
        out = cv2.cvtColor(arr, BAYER_CODE)
    if out.ndim == 3:
        out = enhance_bgr(out, gamma, clahe, wb_red, wb_blue,
                          highlight, highlight_knee)
    else:
        # Mono path: gamma + highlight, no WB (no color).
        if gamma is not None and abs(gamma - 1.0) > 1e-3:
            table = (255.0 * (np.arange(256) / 255.0) ** gamma).astype("uint8")
            out = cv2.LUT(out, table)
        if highlight is not None and highlight > 0:
            table = np.arange(256, dtype=np.float32)
            excess = np.maximum(table - highlight_knee, 0)
            table = table - excess * highlight
            out = cv2.LUT(out, np.clip(table, 0, 255).astype("uint8"))
    cv2.imwrite(png_path, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", default=None,
                    help="trial folder name (under data/) or absolute path. "
                         "Default: most recent trial.")
    ap.add_argument("--pattern", default="*.npy",
                    help="glob inside raw/ (default: *.npy)")
    ap.add_argument("--keep-mono", action="store_true",
                    help="skip Bayer demosaic, save grayscale PNGs")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="gamma correction; <1.0 brightens shadows "
                         "(try 0.5 for a strong sqrt lift, 0.7 for milder).")
    ap.add_argument("--clahe", action="store_true",
                    help="Apply CLAHE on L channel (LAB) for strong local "
                         "shadow boost. Amplifies noise.")
    ap.add_argument("--wb-red", type=float, default=1.0,
                    help="Host-side red-channel multiplier (replaces the "
                         "camera-side BAL_RATIO_RED, which is bypassed when "
                         "IspEnable=False). 1.0 = no change.")
    ap.add_argument("--wb-blue", type=float, default=1.0,
                    help="Host-side blue-channel multiplier. 1.0 = no change.")
    ap.add_argument("--auto-wb", action="store_true",
                    help="Estimate wb_red and wb_blue from the first frame "
                         "using the Gray World assumption (scene average = "
                         "neutral gray). Overrides --wb-red / --wb-blue.")
    ap.add_argument("--highlight", type=float, default=0.0,
                    help="Highlight compression strength 0..1. Pixels above "
                         "--highlight-knee get pulled down by this factor "
                         "(0 = off, 0.5 = halve excess, 1 = clip to knee). "
                         "Try 0.5 for blown-out bright bands.")
    ap.add_argument("--highlight-knee", type=int, default=192,
                    help="Pixel value where highlight compression starts. "
                         "Default 192 = top ~25%% of the dynamic range.")
    args = ap.parse_args()

    trial_dir = resolve_trial_dir(args.trial) if args.trial else find_latest_trial()
    raw_dir = os.path.join(trial_dir, "raw")
    png_dir = os.path.join(trial_dir, "png")
    if not os.path.isdir(raw_dir):
        print(f"[FATAL] no raw/ in {trial_dir}")
        return 1
    os.makedirs(png_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(raw_dir, args.pattern)))
    if not files:
        print(f"[empty] no files match {args.pattern} in {raw_dir}")
        return 1

    wb_red, wb_blue = args.wb_red, args.wb_blue
    if args.auto_wb:
        wb_red, wb_blue = compute_gray_world_wb(files[0])
        print(f"[auto-wb] estimated from {os.path.basename(files[0])}: "
              f"wb_red={wb_red:.3f}  wb_blue={wb_blue:.3f}")

    print(f"[trial]   {trial_dir}")
    print(f"[convert] {len(files)} .npy -> .png  "
          f"(wb_red={wb_red:.3f}, wb_blue={wb_blue:.3f}, "
          f"gamma={args.gamma}, highlight={args.highlight}@{args.highlight_knee}, "
          f"clahe={args.clahe})")
    for i, npy in enumerate(files):
        base = os.path.basename(npy)[:-4]  # strip .npy
        png = os.path.join(png_dir, base + ".png")
        convert_one(npy, png, args.keep_mono, args.gamma, args.clahe,
                    wb_red, wb_blue, args.highlight, args.highlight_knee)
        if i % 50 == 0 or i == len(files) - 1:
            print(f"  [{i + 1}/{len(files)}] {base}.png")
    print(f"[done]    PNGs in {png_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
