"""
01_snapshot.py

Grab ONE externally-triggered frame from each camera, demosaic to BGR,
save as PNG. For quick lighting / framing / focus checks between
high-speed runs.

The external trigger (function generator) MUST still be running -
this script waits for one rising edge per camera, same as
03_capture.py. All settings (exposure, gain, ROI, pixel
format, trigger source, etc.) are imported from 03_capture
so a snapshot reflects exactly what the main capture would see.

Output:
    <project>/data/snapshots/<YYYY-MM-DD_HH-MM-SS>_cam{i}_{serial}.png

Run:
    python code/01_snapshot.py
    python code/01_snapshot.py --auto-wb-once
        Re-enables BalanceWhiteAuto=Continuous, lets it converge on the
        current scene/lighting for ~3 s, locks it back to Off, prints the
        per-camera Red/Blue ratios, and suggests values to paste into
        03_capture.py's BAL_RATIO_RED / BAL_RATIO_BLUE.
"""

import argparse
import datetime
import os
import sys
import time

try:
    import PySpin
except ImportError as e:
    print("[FATAL] Could not import PySpin. Activate the Spinnaker venv.")
    print("        Error:", e)
    sys.exit(1)

# Reuse the same configuration + helpers as the main capture script so
# the snapshot has identical lighting/exposure/ROI to a real run.
# The main capture module (03_capture.py) holds the shared camera
# configuration + helper functions. Its filename starts with a digit,
# so it can't be pulled in with a normal `import`; load it by path via
# importlib and re-export the helpers we need.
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
read_float = capture.read_float
GET_NEXT_IMAGE_TIMEOUT_MS = capture.GET_NEXT_IMAGE_TIMEOUT_MS

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
SNAPSHOT_DIR = os.path.join(_PROJECT_ROOT, "data", "snapshots")
AUTO_WB_DURATION_S = 3.0   # how long to let Continuous WB converge


def run_auto_wb_once(cams, serials):
    """Re-enable BalanceWhiteAuto=Continuous, drain frames so the
    camera's auto-WB algorithm converges on the current scene, then
    lock by setting BalanceWhiteAuto=Off. Returns a list of
    {Red, Green, Blue} dicts (one per camera).

    Acquisition must already be running (cam.BeginAcquisition called)
    so the camera has frames to analyze.
    """
    print(f"\n[auto-wb] running Continuous WB for {AUTO_WB_DURATION_S}s ...")
    for cam in cams:
        set_enum(cam.GetNodeMap(), "BalanceWhiteAuto", "Continuous")

    # Drain frames while auto-WB converges. We don't care about the
    # pixel data here, only that the camera is processing live frames.
    t0 = time.time()
    drained = [0] * len(cams)
    while time.time() - t0 < AUTO_WB_DURATION_S:
        for idx, cam in enumerate(cams):
            try:
                img = cam.GetNextImage(1000)
                drained[idx] += 1
                img.Release()
            except PySpin.SpinnakerException:
                pass
    print(f"  drained frames: {drained}")

    # Lock the just-converged values by switching back to Off.
    results = []
    for idx, cam in enumerate(cams):
        nm = cam.GetNodeMap()
        set_enum(nm, "BalanceWhiteAuto", "Off")
        wb = {}
        for ch in ("Red", "Green", "Blue"):
            if set_enum(nm, "BalanceRatioSelector", ch):
                wb[ch] = read_float(nm, "BalanceRatio")
        results.append(wb)
        r = wb.get("Red")
        g = wb.get("Green")
        b = wb.get("Blue")
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
        print(f"  cam{idx} {serials[idx]}: R={fmt(r)}  G={fmt(g)}  B={fmt(b)}")

    # Print the values the user should paste into 03_capture.py.
    reds = [w["Red"] for w in results if w.get("Red") is not None]
    blues = [w["Blue"] for w in results if w.get("Blue") is not None]
    if reds and blues:
        avg_r = sum(reds) / len(reds)
        avg_b = sum(blues) / len(blues)
        print(f"\n[suggest] paste into code/03_capture.py:")
        print(f"    BAL_RATIO_RED  = {avg_r:.3f}")
        print(f"    BAL_RATIO_BLUE = {avg_b:.3f}")
        print(f"  (averaged across {len(reds)} cameras; individual values"
              f" are listed above if you'd rather match one specific cam)")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto-wb-once", action="store_true",
                    help="Before taking the snapshot, run BalanceWhiteAuto="
                         "Continuous for a few seconds, lock the result, "
                         "and print Red/Blue ratios so you can paste them "
                         "into 03_capture.py.")
    args = ap.parse_args()

    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"[snapshot] writing to {SNAPSHOT_DIR}  prefix={stamp}_")
    if args.auto_wb_once:
        print("[snapshot] --auto-wb-once: will lock white balance to scene")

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

    try:
        safe_init_with_retry(cams)

        for cam, serial in zip(cams, serials):
            configure_camera_for_external_trigger(cam, serial)

        # ImageProcessor for Bayer -> BGR8. For a single frame the cost
        # is negligible, so we always demosaic here.
        processor = PySpin.ImageProcessor()
        try:
            processor.SetColorProcessing(
                PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
        except PySpin.SpinnakerException:
            pass

        for cam in cams:
            cam.BeginAcquisition()

        # Optional one-shot Auto-WB lock. Runs inside the same
        # acquisition session so the camera has live frames to converge
        # against, then locks BalanceWhiteAuto back to Off before we
        # grab the actual snapshot.
        if args.auto_wb_once:
            run_auto_wb_once(cams, serials)

        try:
            for i, (cam, serial) in enumerate(zip(cams, serials)):
                print(f"\n[wait] cam{i} {serial}: waiting for one trigger...")
                try:
                    img = cam.GetNextImage(GET_NEXT_IMAGE_TIMEOUT_MS)
                except PySpin.SpinnakerException as ex:
                    print(f"  [timeout] cam{i}: {ex}")
                    print(f"  -> Is the function generator running? "
                          f"Is Line0 wired correctly?")
                    continue
                try:
                    if img.IsIncomplete():
                        print(f"  [warn] cam{i}: incomplete image "
                              f"status={img.GetImageStatus()}")
                        continue
                    try:
                        converted = processor.Convert(img, PySpin.PixelFormat_BGR8)
                    except PySpin.SpinnakerException as ex:
                        print(f"  [warn] convert failed ({ex}); "
                              f"saving raw Bayer instead.")
                        converted = img
                    fname = f"{stamp}_cam{i}_{serial}.png"
                    path = os.path.join(SNAPSHOT_DIR, fname)
                    converted.Save(path)
                    try:
                        mean_px = float(img.GetNDArray().mean())
                    except Exception:
                        mean_px = float("nan")
                    print(f"  [save] {fname}  mean_px={mean_px:.1f}")
                    if converted is not img:
                        try:
                            converted.Release()
                        except Exception:
                            pass
                finally:
                    try:
                        img.Release()
                    except Exception:
                        pass
        finally:
            for cam in cams:
                try:
                    cam.EndAcquisition()
                except PySpin.SpinnakerException:
                    pass

    except PySpin.SpinnakerException as ex:
        print(f"[FATAL] Spinnaker exception: {ex}")
    finally:
        # Drop every reference to a CameraPtr before cam_list.Clear(),
        # otherwise Clear() raises [-1004]. Both `cam` and `converted`
        # may still be bound from the for-loops above; null them too.
        cam = None  # noqa: F841 - intentional, drops loop-var refcount
        for idx in range(len(cams)):
            try:
                cams[idx].DeInit()
            except Exception as ex:
                print(f"[warn] DeInit: {ex}")
            cams[idx] = None
        cams = None
        import gc
        gc.collect()
        try:
            cam_list.Clear()
        except Exception as ex:
            print(f"[warn] cam_list.Clear: {ex}")
        try:
            system.ReleaseInstance()
        except Exception as ex:
            print(f"[warn] ReleaseInstance: {ex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
