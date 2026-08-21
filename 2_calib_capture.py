"""
02_calib_capture.py

Plain image recorder: FREE-RUN every camera and save a fixed number of
frames (default 30) per camera to disk. No checkerboard detection, no
calibration solve - just grab and store. Use the saved PNGs for camera-lens
calibration later, or just to eyeball framing / exposure.

FREE-RUNS the cameras (TriggerMode forced Off): you do NOT need the function
generator. Reuses the exposure / gain / ROI / pixel-format settings from
03_capture.py (via configure_camera_for_external_trigger) so the frames match
a real recording's optics. Lighting/exposure is left exactly as configured -
the script does not touch it.

Output (one folder per camera, keyed by serial):
    <project>/data/calib/<YYYY-MM-DD_HH-MM-SS>/cam{i}_{serial}/frame_000.png

Run:
    python code/02_calib_capture.py
        Save 30 frames per camera (one every 1.5 s), then stop.

    python code/02_calib_capture.py --count 50 --interval 1.0
        50 frames per camera, one every 1.0 s.

    python code/02_calib_capture.py --count 0
        Keep saving until you hit Ctrl-C (no fixed target).

    python code/02_calib_capture.py --gray
        Save 8-bit grayscale PNGs (smaller files).
"""

import argparse
import datetime
import gc
import os
import sys
import time

try:
    import cv2
except ImportError:
    print("[FATAL] OpenCV required for PNG write. pip install opencv-python")
    sys.exit(1)

try:
    import PySpin
except ImportError as e:
    print("[FATAL] Could not import PySpin. Activate the Spinnaker venv "
          "(venv_spin43).")
    print("        Error:", e)
    sys.exit(1)

# The main capture module (03_capture.py) holds the shared camera
# configuration + helper functions. Its filename starts with a digit, so it
# can't be pulled in with a normal `import`; load it by path via importlib
# and re-export the helpers we need.
import importlib.util as _ilu
_cap_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "03_capture.py")
_spec = _ilu.spec_from_file_location("capture", _cap_path)
capture = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(capture)

configure_camera_for_external_trigger = capture.configure_camera_for_external_trigger
get_serial = capture.get_serial
safe_init_with_retry = capture.safe_init_with_retry
set_enum = capture.set_enum

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
CALIB_ROOT = os.path.join(_PROJECT_ROOT, "data", "calib")

# How long to wait for a free-run frame before giving up on a grab.
GRAB_TIMEOUT_MS = 1000


def force_free_run(cam):
    """Put the camera into untriggered continuous acquisition and ask the
    stream to always hand us the NEWEST frame (drop the backlog), so an
    interval grab reflects the scene RIGHT NOW. Exposure/gain are left exactly
    as 03_capture.py configured them - lighting is yours to control."""
    nm = cam.GetNodeMap()
    set_enum(nm, "TriggerMode", "Off")
    set_enum(nm, "AcquisitionMode", "Continuous")
    # Stream buffer policy lives on the transport-layer stream nodemap.
    try:
        snm = cam.GetTLStreamNodeMap()
        set_enum(snm, "StreamBufferHandlingMode", "NewestOnly")
    except PySpin.SpinnakerException:
        pass


def grab_bgr(cam, processor):
    """Grab one free-run frame, demosaic to BGR8 with Spinnaker (correct Bayer
    phase), return an HxWx3 uint8 BGR ndarray, or None on timeout / incomplete
    frame."""
    try:
        img = cam.GetNextImage(GRAB_TIMEOUT_MS)
    except PySpin.SpinnakerException:
        return None
    try:
        if img.IsIncomplete():
            return None
        try:
            conv = processor.Convert(img, PySpin.PixelFormat_BGR8)
            arr = conv.GetNDArray().copy()
            try:
                conv.Release()
            except Exception:
                pass
        except PySpin.SpinnakerException:
            # Mono sensor or convert failed: hand back the raw frame.
            arr = img.GetNDArray().copy()
        return arr
    finally:
        try:
            img.Release()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=30,
                    help="frames to save PER CAMERA, then stop (default 30). "
                         "0 = save until Ctrl-C.")
    ap.add_argument("--interval", type=float, default=1.5,
                    help="seconds between saved frames (default 1.5).")
    ap.add_argument("--gray", action="store_true",
                    help="save 8-bit grayscale PNGs (smaller files).")
    args = ap.parse_args()

    os.makedirs(CALIB_ROOT, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = os.path.join(CALIB_ROOT, stamp)

    print(f"[capture] free-run capture (NO function generator needed)")
    print(f"[capture] writing to {session_dir}")
    target = "until Ctrl-C" if args.count == 0 else f"{args.count} per cam"
    print(f"[capture] interval={args.interval}s  target={target}  "
          f"format={'GRAY' if args.gray else 'BGR'}\n")

    system = PySpin.System.GetInstance()
    cam_list = system.GetCameras()
    n = cam_list.GetSize()
    print(f"[detect] found {n} camera(s)")
    if n == 0:
        cam_list.Clear()
        system.ReleaseInstance()
        print("[FATAL] No cameras detected.")
        return 1

    cams = [cam_list.GetByIndex(i) for i in range(n)]
    serials = [get_serial(c) for c in cams]
    for i, s in enumerate(serials):
        print(f"  cam{i} serial = {s}")

    # Per-camera output dirs + saved-frame counters.
    cam_dirs = []
    for i, s in enumerate(serials):
        d = os.path.join(session_dir, f"cam{i}_{s}")
        os.makedirs(d, exist_ok=True)
        cam_dirs.append(d)
    saved = [0] * len(cams)

    try:
        safe_init_with_retry(cams)

        for cam, serial in zip(cams, serials):
            configure_camera_for_external_trigger(cam, serial)
            force_free_run(cam)  # override the trigger config to free-run

        processor = PySpin.ImageProcessor()
        try:
            processor.SetColorProcessing(
                PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
        except PySpin.SpinnakerException:
            pass

        for cam in cams:
            cam.BeginAcquisition()

        print("\n[run] capturing... (Ctrl-C to stop early)\n")
        try:
            while True:
                if args.count and all(s >= args.count for s in saved):
                    print("\n[run] reached target frame count for all cameras.")
                    break
                for i, cam in enumerate(cams):
                    if args.count and saved[i] >= args.count:
                        continue
                    bgr = grab_bgr(cam, processor)
                    if bgr is None:
                        print(f"  cam{i}: [skip] no frame (timeout/incomplete)")
                        continue
                    out = bgr
                    if args.gray and bgr.ndim == 3:
                        out = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    fname = f"frame_{saved[i]:03d}.png"
                    cv2.imwrite(os.path.join(cam_dirs[i], fname), out)
                    saved[i] += 1
                    print(f"  cam{i}: [save] {fname}  (total {saved[i]})")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n[run] stopped by user (Ctrl-C).")
        finally:
            for cam in cams:
                try:
                    cam.EndAcquisition()
                except PySpin.SpinnakerException:
                    pass

    except PySpin.SpinnakerException as ex:
        print(f"[FATAL] Spinnaker exception: {ex}")
    finally:
        cam = None  # noqa: F841 - drop loop-var refcount before Clear()
        for idx in range(len(cams)):
            try:
                cams[idx].DeInit()
            except Exception as ex:
                print(f"[warn] DeInit: {ex}")
            cams[idx] = None
        cams = None
        gc.collect()
        try:
            cam_list.Clear()
        except Exception as ex:
            print(f"[warn] cam_list.Clear: {ex}")
        try:
            system.ReleaseInstance()
        except Exception as ex:
            print(f"[warn] ReleaseInstance: {ex}")

    print("\n[done] saved per camera:")
    for i, (s, d) in enumerate(zip(saved, cam_dirs)):
        print(f"  cam{i}: {s} frames -> {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
