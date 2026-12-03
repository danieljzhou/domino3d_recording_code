"""
03_capture.py

Diagnostic script for verifying external hardware triggering of
Teledyne FLIR Blackfly S USB3 cameras via PySpin / Spinnaker.

Wiring assumed:
    - Camera GPIO black wire / Pin 2 = opto-isolated input (Line0)
    - Camera GPIO blue wire  / Pin 5 = opto-isolated ground
    - Function generator Gen Out center -> both black wires (in parallel)
    - Function generator Gen Out shield  -> both blue wires (in parallel)
    - Function generator: 0..5 V square wave, ~1 Hz for testing

Run:
    python 03_capture.py

What this script does:
    1. Enumerates all connected cameras and prints their serial numbers.
    2. Defensively configures each camera for external trigger from Line0.
    3. Polls Line0 status for ~5 seconds at 10 Hz BEFORE acquisition starts
       (this catches the "Line0 always True" symptom).
    4. Begins acquisition, waits for hardware triggers, saves 20 frames
       per camera as PNG into ./blackfly_sync_test/.
    5. Logs metadata to sync_log.csv.
    6. Analyzes the CSV to compare per-frame camera timestamps between
       cam0 and cam1 (sync check).

How to interpret the results (also see comments inline):

  - Line0 Status always True
        ==> The opto-isolated input is sitting at its "active" rail
            constantly. Common causes:
              * Generator center / shield swapped.
              * Generator output disabled, or DC offset pegged high/low.
              * Generator amplitude < the opto's threshold so the line
                never transitions (it just shows the rest state).
              * Wiring not actually reaching Line0 (wrong pin).
            With Line0 stuck high, no rising edge ever occurs, so
            GetNextImage will time out repeatedly.

  - Line0 Status toggling True/False during the 5 s poll
        ==> The opto sees real edges. Triggering should work.
            If GetNextImage still times out, the issue is likely
            TriggerSource / TriggerActivation / TriggerMode config.

  - Repeated GetNextImage timeout
        ==> Camera never saw a valid rising edge while armed.
            Check: TriggerMode=On, TriggerSource=Line0,
            TriggerActivation=RisingEdge, exposure < trigger period,
            and that Line0 actually toggles (step above).

  - Saved frames from both cameras
        ==> Hardware sync is working. The analysis step at the end
            prints |t_cam0 - t_cam1| per frame in milliseconds.
            For a shared trigger, this should be sub-millisecond
            (typically tens of microseconds) and roughly constant.
            Growing skew across frames means the cameras are NOT
            sharing the same trigger edge (each is free-running off
            its own source).
"""

import os
import sys
import csv
import time
import datetime
import numpy as np
from typing import List, Optional

try:
    import PySpin
except ImportError as e:
    print("[FATAL] Could not import PySpin. Activate the Spinnaker venv first.")
    print("        Error:", e)
    sys.exit(1)


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
# Repo layout (paths resolved from THIS file's location so the script
# can be launched from anywhere):
#   <project>/
#     code/03_capture.py    <- this file
#     code/05_npy_to_png.py
#     data/<trial>/raw/   <- .npy frames written here
#     data/<trial>/png/   <- 05_npy_to_png.py writes PNGs here later
#     data/<trial>/sync_log.csv
#     data/<trial>/line0_poll.csv
# Each run gets a fresh trial folder named with the local timestamp.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_DATA_ROOT = os.path.join(_PROJECT_ROOT, "data")
TRIAL_NAME = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
TRIAL_DIR = os.path.join(_DATA_ROOT, TRIAL_NAME)
OUTPUT_DIR = os.path.join(TRIAL_DIR, "raw")   # .npy frames go here
PNG_DIR = os.path.join(TRIAL_DIR, "png")      # offline converter writes here
CSV_PATH = os.path.join(TRIAL_DIR, "sync_log.csv")
LINE0_POLL_CSV = os.path.join(TRIAL_DIR, "line0_poll.csv")

FRAMES_PER_CAMERA = 1200
GET_NEXT_IMAGE_TIMEOUT_MS = 5000

# Exposure in microseconds. SHORT exposure freezes motion; the tradeoff
# is you have to crank gain to keep the image bright, which adds noise.
# Motion-freeze rule of thumb: blur in pixels = exposure_s * pixel_speed.
# So for a subject crossing the frame in 0.1 s on a 1000-px wide image
# (= 10000 px/s):
#   1000 us -> 10 px blur (smeary)
#   500  us -> 5  px blur (acceptable)
#   200  us -> 2  px blur (sharp)
#   100  us -> 1  px blur (very sharp, needs lots of light/gain)
# Camera min is usually 4-15 us; 500 us is a good starting point.
EXPOSURE_TIME_US = 150.0

# Gain in dB. Each +6 dB doubles brightness but adds ~sqrt(2)x noise.
# At very short exposures you'll need a lot of gain to compensate.
#   0 dB    : noise-free floor (only useful with long exposure / bright scene)
#   12 dB   : moderate, usable
#   24 dB   : noisy but fine for motion-frozen frames
#   36 dB   : visibly grainy
#   ~47 dB  : BFS hardware max on most models
# To match the brightness of (10000 us, 12 dB) at 500 us, you need
# +26 dB more gain -> ~38 dB. That's noisy; better to ALSO open the
# aperture and/or add light.
GAIN_DB = 24.0

# If a saved frame's mean pixel value is below this, print a [dark] warning.
DARK_FRAME_MEAN_THRESHOLD = 5.0

# Color output. If True, set the camera to a Bayer pixel format on-wire
# (1 byte/pixel, same bandwidth as mono) and demosaic to BGR8 on the host
# before saving as a color PNG. If your camera model is monochrome
# (no "C" in the part number, e.g. BFS-U3-XXS6M), set this to False -
# no Bayer formats will be available and configure will fall back to mono.
COLOR_OUTPUT = True

# Trigger overlap. "ReadOut" allows the next exposure to begin during the
# previous frame's sensor readout, which is REQUIRED to hit high FPS with
# external triggers. "Off" forces the camera to wait for full readout
# before accepting the next trigger and caps you near the sensor's
# readout-limited frame rate.
TRIGGER_OVERLAP = "ReadOut"

# Region of Interest (ROI) - crops the sensor readout area, which both
# raises the achievable FPS (Height cut == fewer rows to read out) and
# lowers USB3 bandwidth.
#
# Reference (BFS-U3-13Y3, 1.3 MP, fast sensor):
#   full 1280x1024 -> 170 fps    800x600 -> 284 fps
#   640x480       -> 351 fps    320x240 -> 663 fps
#
# Target 300 Hz w/ dual cameras over USB3:
#   720x540  ~315 fps achievable, ~117 MB/s per cam   <- recommended start
#   640x480  ~350 fps, ~92  MB/s per cam              <- safest
#   800x600  ~284 fps, ~144 MB/s per cam              <- may not hit 300
#
# Set ROI_ENABLE=False to skip cropping (use full sensor).
# The helper rounds Width/Height to the camera's step and centers OffsetX/Y.
ROI_ENABLE = True
ROI_WIDTH = 720
# At 720x540 the BFS readout time on these sensors is ~5 ms, capping
# output at ~200 Hz regardless of trigger frequency. Cutting Height in
# half halves the readout time. 720x360 matches the older dual_hw_sync.py
# config that ran at 420 Hz, so it gives margin for 300 Hz.
ROI_HEIGHT = 360

# Per-camera USB3 throughput cap in bytes/sec. Default Spinnaker value is
# ~380 MB/s. With two cameras on one host bus, drop this to leave
# headroom for the other camera. None = leave at camera default.
DEVICE_LINK_THROUGHPUT_LIMIT = 200_000_000  # 200 MB/s per camera

# White-balance channel multipliers. BalanceWhiteAuto is forced Off, but
# the camera still retains whatever per-channel BalanceRatio was last
# written (by SpinView, a previous Auto-WB session, or factory default).
# Two cameras with different stale ratios produce different raw means
# even with identical exposure/gain - that looks like "weird colors".
# 1.0 = neutral / pass-through. Green is the reference (not adjustable).
# To tune for your scene: increase BAL_RATIO_RED if image is too cyan,
# decrease if too magenta; same for BAL_RATIO_BLUE vs yellow.
BAL_RATIO_RED = 2.0
BAL_RATIO_BLUE = 0.8

LINE0_POLL_DURATION_S = 5.0
LINE0_POLL_HZ = 10.0


# ------------------------------------------------------------------
# Defensive node-access helpers
#
# Different Blackfly S models / firmware revisions expose slightly
# different node sets. Every setter below checks IsAvailable + IsWritable
# (or IsReadable) before touching the node, and prints what it did.
# ------------------------------------------------------------------
def _node_status(node) -> str:
    try:
        return "avail={} read={} write={}".format(
            PySpin.IsAvailable(node),
            PySpin.IsReadable(node),
            PySpin.IsWritable(node),
        )
    except Exception:
        return "status-unknown"


def set_enum(nodemap, name: str, entry_name: str) -> bool:
    """Set an enumeration node by symbolic entry name. Returns True on success."""
    try:
        node = PySpin.CEnumerationPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsWritable(node):
            print(f"  [skip] enum {name} not writable ({_node_status(node)})")
            return False
        entry = node.GetEntryByName(entry_name)
        if not PySpin.IsAvailable(entry) or not PySpin.IsReadable(entry):
            print(f"  [skip] enum {name} has no usable entry '{entry_name}'")
            return False
        node.SetIntValue(entry.GetValue())
        print(f"  [ok]   {name} = {entry_name}")
        return True
    except PySpin.SpinnakerException as ex:
        print(f"  [err]  set_enum({name}, {entry_name}): {ex}")
        return False


def set_float(nodemap, name: str, value: float) -> bool:
    try:
        node = PySpin.CFloatPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsWritable(node):
            print(f"  [skip] float {name} not writable ({_node_status(node)})")
            return False
        lo, hi = node.GetMin(), node.GetMax()
        clamped = max(lo, min(hi, value))
        node.SetValue(clamped)
        print(f"  [ok]   {name} = {clamped}  (range [{lo}, {hi}])")
        return True
    except PySpin.SpinnakerException as ex:
        print(f"  [err]  set_float({name}, {value}): {ex}")
        return False


def set_bool(nodemap, name: str, value: bool) -> bool:
    try:
        node = PySpin.CBooleanPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsWritable(node):
            print(f"  [skip] bool {name} not writable ({_node_status(node)})")
            return False
        node.SetValue(value)
        print(f"  [ok]   {name} = {value}")
        return True
    except PySpin.SpinnakerException as ex:
        print(f"  [err]  set_bool({name}, {value}): {ex}")
        return False


def set_int_step(nodemap, name: str, value: int) -> Optional[int]:
    """Set an integer node, clamping to [min,max] and rounding DOWN to the
    camera's required increment (e.g. Width might require multiples of 4).
    Returns the actual value written, or None on failure."""
    try:
        node = PySpin.CIntegerPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsWritable(node):
            print(f"  [skip] int {name} not writable ({_node_status(node)})")
            return None
        lo, hi = node.GetMin(), node.GetMax()
        inc = node.GetInc() if node.GetInc() > 0 else 1
        v = max(lo, min(hi, int(value)))
        v = (v // inc) * inc
        v = max(lo, v)
        node.SetValue(v)
        print(f"  [ok]   {name} = {v}  (range [{lo}, {hi}] step {inc})")
        return v
    except PySpin.SpinnakerException as ex:
        print(f"  [err]  set_int_step({name}, {value}): {ex}")
        return None


def configure_roi(nodemap, target_w: int, target_h: int) -> None:
    """Apply a centered ROI of approximately target_w x target_h.

    Order matters: zero the offsets first (otherwise they constrain
    Width/Height max), then write Width and Height, then center the
    offsets using the live max values reported by the camera.
    """
    print(f"  [roi]  requesting {target_w}x{target_h}")
    # Step 1: free up the offsets
    set_int_step(nodemap, "OffsetX", 0)
    set_int_step(nodemap, "OffsetY", 0)
    # Step 2: set width / height (with step rounding). The helper prints
    # the actual value used, so no need to capture the return here.
    set_int_step(nodemap, "Width", target_w)
    set_int_step(nodemap, "Height", target_h)
    # Step 3: center the ROI. OffsetX/Y max = sensor_dim - current_dim.
    try:
        ox_node = PySpin.CIntegerPtr(nodemap.GetNode("OffsetX"))
        oy_node = PySpin.CIntegerPtr(nodemap.GetNode("OffsetY"))
        if PySpin.IsAvailable(ox_node) and PySpin.IsWritable(ox_node):
            set_int_step(nodemap, "OffsetX", ox_node.GetMax() // 2)
        if PySpin.IsAvailable(oy_node) and PySpin.IsWritable(oy_node):
            set_int_step(nodemap, "OffsetY", oy_node.GetMax() // 2)
    except PySpin.SpinnakerException as ex:
        print(f"  [warn] center ROI: {ex}")


def read_float(nodemap, name: str) -> Optional[float]:
    try:
        node = PySpin.CFloatPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsReadable(node):
            return None
        return float(node.GetValue())
    except PySpin.SpinnakerException:
        return None


def read_enum_current(nodemap, name: str) -> Optional[str]:
    try:
        node = PySpin.CEnumerationPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsReadable(node):
            return None
        entry = node.GetCurrentEntry()
        if not PySpin.IsAvailable(entry) or not PySpin.IsReadable(entry):
            return None
        return entry.GetSymbolic()
    except PySpin.SpinnakerException:
        return None


def read_bool(nodemap, name: str) -> Optional[bool]:
    try:
        node = PySpin.CBooleanPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsReadable(node):
            return None
        return bool(node.GetValue())
    except PySpin.SpinnakerException:
        return None


def read_string(nodemap, name: str) -> Optional[str]:
    try:
        node = PySpin.CStringPtr(nodemap.GetNode(name))
        if not PySpin.IsAvailable(node) or not PySpin.IsReadable(node):
            return None
        return node.GetValue()
    except PySpin.SpinnakerException:
        return None


# ------------------------------------------------------------------
# Camera configuration
# ------------------------------------------------------------------
def get_serial(cam) -> str:
    """Read serial from the TL device nodemap (works pre-Init)."""
    try:
        tl_nodemap = cam.GetTLDeviceNodeMap()
        s = read_string(tl_nodemap, "DeviceSerialNumber")
        return s if s else "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def safe_init_with_retry(cams, attempts: int = 3, backoff_s: float = 1.5) -> None:
    """Call cam.Init() on every camera, retrying on the transient [-1008]
    "Could not read the XML URL" failure.

    [-1008] usually means a previous session didn't DeInit cleanly, so
    either the camera firmware or the macOS USB stack is in a sticky
    state. A short sleep + retry clears it most of the time. If it
    still fails, raises the last exception with a helpful message.
    """
    for idx, cam in enumerate(cams):
        last_ex = None
        for attempt in range(1, attempts + 1):
            try:
                cam.Init()
                last_ex = None
                break
            except PySpin.SpinnakerException as ex:
                last_ex = ex
                print(f"[init] cam{idx} attempt {attempt}/{attempts} failed: {ex}")
                time.sleep(backoff_s)
        if last_ex is not None:
            print("[FATAL] Init still failing after retries. Fix:")
            print("  1. Unplug BOTH cameras from USB, wait 10 s, replug.")
            print("  2. Make sure SpinView isn't open.")
            print("  3. Use different USB ports (different controllers).")
            raise last_ex


def configure_camera_for_external_trigger(cam, serial: str) -> bool:
    """Apply all trigger / exposure settings defensively. Returns True on success."""
    print(f"\n[configure] camera serial={serial}")
    nodemap = cam.GetNodeMap()

    # Trigger must be OFF before editing any trigger-related nodes,
    # otherwise the camera will reject the writes.
    print(" - disabling TriggerMode before editing")
    set_enum(nodemap, "TriggerMode", "Off")

    # Pixel format. For color we try Bayer formats in order of preference.
    # On-wire it's still 1 byte/pixel so USB3 bandwidth is unchanged from
    # mono; we demosaic to BGR8 in software before saving.
    if COLOR_OUTPUT:
        bayer_candidates = ["BayerRG8", "BayerGB8", "BayerGR8", "BayerBG8"]
        ok = False
        for pf in bayer_candidates:
            if set_enum(nodemap, "PixelFormat", pf):
                ok = True
                break
        if not ok:
            print("  [warn] no Bayer format accepted - sensor is likely "
                  "monochrome. Falling back to Mono8.")
            set_enum(nodemap, "PixelFormat", "Mono8")
    else:
        set_enum(nodemap, "PixelFormat", "Mono8")

    # ROI / crop. Set after PixelFormat because Width step can depend on it.
    if ROI_ENABLE:
        configure_roi(nodemap, ROI_WIDTH, ROI_HEIGHT)

    # USB3 per-camera bandwidth cap. Useful when running 2+ cameras on
    # one host bus so no single camera starves the others.
    if DEVICE_LINK_THROUGHPUT_LIMIT is not None:
        set_int_step(nodemap, "DeviceLinkThroughputLimit",
                     DEVICE_LINK_THROUGHPUT_LIMIT)

    # --- High-FPS tweaks (from previous high_speed.py / dual_hw_sync.py runs) ---
    # SensorReadoutMode=Fast was flagged in the older scripts as "the key
    # node for >200 FPS". Some sensors don't expose it; set_enum skips
    # silently if missing.
    set_enum(nodemap, "SensorReadoutMode", "Fast")

    # Disable the on-camera ISP pipeline. These add per-frame latency that
    # serializes readout and caps FPS. We can demosaic on the host instead.
    set_bool(nodemap, "IspEnable", False)
    set_bool(nodemap, "GammaEnable", False)
    set_bool(nodemap, "SharpeningEnable", False)

    # Acquisition mode
    set_enum(nodemap, "AcquisitionMode", "Continuous")

    # Exposure: turn auto off, set Timed mode, set time in microseconds
    set_enum(nodemap, "ExposureAuto", "Off")
    set_enum(nodemap, "ExposureMode", "Timed")
    set_float(nodemap, "ExposureTime", EXPOSURE_TIME_US)

    # Gain: turn auto off if available (Blackfly S supports it; harmless to try),
    # then write the desired Gain in dB. set_float clamps to [min, max].
    set_enum(nodemap, "GainAuto", "Off")
    set_float(nodemap, "Gain", GAIN_DB)

    # --- Disable every other Auto so the two cameras stay identical. ---
    # The big one is BalanceWhiteAuto: if left on, each camera independently
    # tunes its R/G/B channel multipliers and the raw Bayer means diverge
    # between cam0 and cam1 even with the same exposure/gain. That's a
    # likely cause of the earlier 90 vs 26 mean_px asymmetry.
    # set_enum prints [skip] silently if a node isn't present on a model.
    set_enum(nodemap, "BalanceWhiteAuto", "Off")
    set_enum(nodemap, "SaturationAuto", "Off")
    set_enum(nodemap, "HueAuto", "Off")
    set_enum(nodemap, "BlackLevelAuto", "Off")
    set_enum(nodemap, "SharpeningAuto", "Off")

    # Explicit per-channel white-balance multipliers. The Red and Blue
    # channels are selectable; Green is fixed at 1.0 by the camera.
    # Without this both cameras keep whatever ratio was last latched -
    # which is usually different per camera and the source of "weird"
    # color across cam0 vs cam1.
    if set_enum(nodemap, "BalanceRatioSelector", "Red"):
        set_float(nodemap, "BalanceRatio", BAL_RATIO_RED)
    if set_enum(nodemap, "BalanceRatioSelector", "Blue"):
        set_float(nodemap, "BalanceRatio", BAL_RATIO_BLUE)
    # Disable the free-run frame-rate gate. Under external trigger it's
    # bypassed anyway, but leaving it Enabled with a stale target can
    # confuse some firmwares.
    set_bool(nodemap, "AcquisitionFrameRateEnable", False)

    # Select Line0 and put it into Input mode if the firmware permits.
    # On Blackfly S, Line0 is the opto-isolated input and is typically
    # not user-switchable (its LineMode is fixed Input). The set_bool
    # call below will just log [skip] in that case - that's expected.
    set_enum(nodemap, "LineSelector", "Line0")
    set_enum(nodemap, "LineMode", "Input")

    # Configure the trigger itself
    set_enum(nodemap, "TriggerSelector", "FrameStart")
    set_enum(nodemap, "TriggerSource", "Line0")
    set_enum(nodemap, "TriggerActivation", "RisingEdge")

    # TriggerOverlap lets exposure of frame N+1 begin during the readout
    # of frame N. Without it, the camera waits for full readout before
    # accepting the next trigger and you can't hit high FPS.
    set_enum(nodemap, "TriggerOverlap", TRIGGER_OVERLAP)

    # --- Gain check: read back what the camera actually settled on ---
    # Interpretation:
    #   * GainAuto should be "Off" (we forced it). If it reads anything else,
    #     the camera will keep re-tuning Gain frame-to-frame and the two
    #     cameras will drift apart in exposure even with a shared trigger.
    #   * Gain (dB) should match GAIN_DB. If it's clamped (e.g. you asked
    #     for -3 dB but the camera floor is 0), set_float already printed
    #     the clamped value; this block confirms the live value.
    #   * Across two cameras, both rows below should match. A mismatch
    #     means one camera silently rejected a write.
    gain_auto = read_enum_current(nodemap, "GainAuto")
    gain_val = read_float(nodemap, "Gain")
    exp_val = read_float(nodemap, "ExposureTime")
    print(f"  [check] GainAuto={gain_auto}  Gain={gain_val} dB  "
          f"ExposureTime={exp_val} us")
    if gain_auto != "Off":
        print(f"  [warn]  GainAuto is not Off ({gain_auto}); cameras may drift.")
    if gain_val is None:
        print("  [warn]  Gain node not readable — cannot verify gain.")

    # Verify every other Auto is Off so the two cameras stay matched.
    # Any node that's missing on this model prints "n/a" instead of Off.
    auto_nodes = ["ExposureAuto", "BalanceWhiteAuto", "SaturationAuto",
                  "HueAuto", "BlackLevelAuto", "SharpeningAuto"]
    auto_states = {n: (read_enum_current(nodemap, n) or "n/a")
                   for n in auto_nodes}
    print("  [check] auto-states: " +
          "  ".join(f"{k}={v}" for k, v in auto_states.items()))

    # Read back live BalanceRatio per channel. Both cameras should show
    # identical values; if not, one camera silently rejected the write.
    wb = {}
    for ch in ("Red", "Green", "Blue"):
        if set_enum(nodemap, "BalanceRatioSelector", ch):
            wb[ch] = read_float(nodemap, "BalanceRatio")
    wb_str = "  ".join(
        f"{c}={('n/a' if v is None else f'{v:.3f}')}" for c, v in wb.items())
    print(f"  [check] white balance: {wb_str}")
    bad = [k for k, v in auto_states.items() if v not in ("Off", "n/a")]
    if bad:
        print(f"  [warn]  these Auto modes are NOT Off: {bad}")

    # Finally arm the trigger
    if not set_enum(nodemap, "TriggerMode", "On"):
        print(" [FATAL] could not enable TriggerMode")
        return False

    return True


# ------------------------------------------------------------------
# Line0 status polling (pre-acquisition diagnostic)
# ------------------------------------------------------------------
def poll_line0_status(cams: List, serials: List[str]) -> None:
    """
    Poll LineStatus for Line0 on every camera for LINE0_POLL_DURATION_S
    seconds at LINE0_POLL_HZ. Writes a CSV and prints a short summary.

    Interpretation:
      * All readings True  -> line stuck high. Generator likely not
        producing real transitions across the opto threshold, or wiring
        is wrong. Trigger will not fire.
      * All readings False -> line stuck low. Generator off, or polarity
        flipped.
      * Mixed True/False   -> line is toggling at >= 1 Hz, opto sees it.
        Triggering should work; if it doesn't, suspect trigger config.
    """
    print("\n[poll] Line0 status for {:.1f}s at {:.1f} Hz".format(
        LINE0_POLL_DURATION_S, LINE0_POLL_HZ))

    period = 1.0 / LINE0_POLL_HZ
    n_samples = int(LINE0_POLL_DURATION_S * LINE0_POLL_HZ)

    # Make sure LineSelector is on Line0 for every camera before sampling
    for cam in cams:
        try:
            set_enum(cam.GetNodeMap(), "LineSelector", "Line0")
        except Exception as ex:
            print(f"  [warn] could not select Line0: {ex}")

    rows = []
    transitions = [0] * len(cams)
    prev = [None] * len(cams)
    true_count = [0] * len(cams)
    false_count = [0] * len(cams)
    unknown_count = [0] * len(cams)

    t0 = time.time()
    for s in range(n_samples):
        ts = time.time() - t0
        sample = {"sample_index": s, "elapsed_s": f"{ts:.3f}"}
        for i, cam in enumerate(cams):
            val = read_bool(cam.GetNodeMap(), "LineStatus")
            sample[f"cam{i}_serial"] = serials[i]
            sample[f"cam{i}_line0"] = "" if val is None else str(val)
            if val is None:
                unknown_count[i] += 1
            elif val:
                true_count[i] += 1
            else:
                false_count[i] += 1
            if prev[i] is not None and val is not None and val != prev[i]:
                transitions[i] += 1
            prev[i] = val
        rows.append(sample)
        # sleep to next tick (skip if we already overran)
        next_tick = t0 + (s + 1) * period
        delay = next_tick - time.time()
        if delay > 0:
            time.sleep(delay)

    # Write CSV
    if rows:
        fieldnames = list(rows[0].keys())
        with open(LINE0_POLL_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"  wrote {LINE0_POLL_CSV}")

    # Summary + interpretation hint
    for i, serial in enumerate(serials):
        t, fcount, u, tr = true_count[i], false_count[i], unknown_count[i], transitions[i]
        total = t + fcount + u
        print(f"  cam{i} {serial}: True={t}/{total}  False={fcount}/{total}  "
              f"Unknown={u}/{total}  transitions={tr}")
        if tr == 0 and t == total:
            print(f"    -> Line0 appears STUCK HIGH. No rising edges will fire trigger.")
        elif tr == 0 and fcount == total:
            print(f"    -> Line0 appears STUCK LOW. Check generator output / wiring.")
        elif tr == 0:
            print(f"    -> Line0 not toggling (mixed unknowns). Inspect node access.")
        else:
            print(f"    -> Line0 IS toggling. Triggers should arrive.")


# ------------------------------------------------------------------
# Acquisition
# ------------------------------------------------------------------
def acquire_frames(cams: List, serials: List[str]) -> List[dict]:
    """
    Begin acquisition, capture FRAMES_PER_CAMERA frames per camera,
    save PNGs, and return rows for the sync_log.csv.

    Strategy: round-robin across cameras; for each camera, call
    GetNextImage with a generous timeout. A timeout most likely means
    the camera never received a rising edge on Line0.
    """
    print("\n[acquire] beginning acquisition on all cameras")
    print("  save mode: RAW Bayer .npy (no demosaic, no PNG encoding)")
    print("  -> run 05_npy_to_png.py afterwards to convert to color PNGs")

    # Stream-buffer config (from older high_speed.py) - absorbs USB bursts
    # so the host can be a little slow between GetNextImage calls without
    # the camera dropping frames at 300+ Hz.
    for i, cam in enumerate(cams):
        try:
            sn = cam.GetTLStreamNodeMap()
            set_enum(sn, "StreamBufferCountMode", "Manual")
            set_int_step(sn, "StreamBufferCountManual", 256)
            set_enum(sn, "StreamBufferHandlingMode", "OldestFirst")
        except Exception as ex:
            print(f"  [warn] cam{i} stream buffer config: {ex}")

    # --- Startup alignment ---
    # Without this, BeginAcquisition is called on cam0 a few ms before
    # cam1 and cam0 races ahead by ~N trigger periods (we saw N=19 at
    # 400 Hz). To fix: TriggerMode=Off on both, BeginAcquisition both
    # (queues nothing since triggers are ignored), then TriggerMode=On
    # on both in a tight loop. Both cameras start responding to triggers
    # within microseconds of each other.
    print("[align] resetting TriggerMode for synchronized startup")
    for cam in cams:
        set_enum(cam.GetNodeMap(), "TriggerMode", "Off")
    for cam in cams:
        cam.BeginAcquisition()
    # Tight loop = the synchronization barrier. Keep this loop body
    # absolutely minimal so the time skew between cameras is <1 ms.
    for cam in cams:
        set_enum(cam.GetNodeMap(), "TriggerMode", "On")

    # Queue-depth equalization. The TriggerMode-toggle barrier above
    # leaves some residual skew because set_enum() takes 20-50 ms per
    # call (XML lookup + print) - at 400 Hz that's many trigger periods.
    # Read each camera's queued frame count and drain the excess from
    # whichever camera has more so both queues are at the same depth.
    # After that, every GetNextImage on both cameras corresponds to the
    # SAME absolute trigger edge.
    time.sleep(0.05)  # let any in-flight triggers settle into queues

    def _read_queue_depth(cam) -> int:
        sn = cam.GetTLStreamNodeMap()
        for name in ("StreamOutputBufferCount", "StreamFilledBufferCount"):
            try:
                node = PySpin.CIntegerPtr(sn.GetNode(name))
                if PySpin.IsAvailable(node) and PySpin.IsReadable(node):
                    return int(node.GetValue())
            except PySpin.SpinnakerException:
                pass
        return -1

    depths = [_read_queue_depth(c) for c in cams]
    print(f"[align] queue depths after barrier: {depths}")
    if all(d >= 0 for d in depths) and len(depths) > 0:
        target = min(depths)
        for i, cam in enumerate(cams):
            excess = depths[i] - target
            if excess > 0:
                print(f"[align] draining {excess} excess frames from cam{i}")
                for _ in range(excess):
                    try:
                        cam.GetNextImage(100).Release()
                    except PySpin.SpinnakerException:
                        break
        print(f"[align] queues equalized at depth {target}")
    else:
        # Fallback if the camera doesn't expose the queue-depth node.
        # 5-frame symmetric drain - won't fix startup skew but won't hurt.
        print("[align] queue depth nodes unavailable; fixed-warmup fallback")
        for _ in range(5):
            for cam in cams:
                try:
                    cam.GetNextImage(1000).Release()
                except PySpin.SpinnakerException:
                    pass

    log_rows: List[dict] = []
    saved_counts = [0] * len(cams)
    consecutive_timeouts = [0] * len(cams)

    try:
        while min(saved_counts) < FRAMES_PER_CAMERA:
            for i, cam in enumerate(cams):
                if saved_counts[i] >= FRAMES_PER_CAMERA:
                    continue

                serial = serials[i]
                try:
                    img = cam.GetNextImage(GET_NEXT_IMAGE_TIMEOUT_MS)
                except PySpin.SpinnakerException as ex:
                    consecutive_timeouts[i] += 1
                    print(f"  [timeout] cam{i} {serial}: GetNextImage failed "
                          f"({consecutive_timeouts[i]}x). "
                          f"Likely no rising edge on Line0. ({ex})")
                    # If this camera has timed out many times in a row, bail
                    # to avoid blocking forever when the generator is off.
                    if consecutive_timeouts[i] >= 3:
                        print(f"  [give-up] cam{i} {serial}: too many timeouts, "
                              f"skipping for the rest of this run.")
                        saved_counts[i] = FRAMES_PER_CAMERA  # mark "done"
                    continue

                receive_iso = datetime.datetime.now().isoformat()
                incomplete = False
                frame_id = -1
                timestamp_ns = -1
                filename = ""

                try:
                    incomplete = bool(img.IsIncomplete())
                    if incomplete:
                        status = img.GetImageStatus()
                        print(f"  [warn] cam{i} {serial}: incomplete image, "
                              f"status={status}")
                    else:
                        try:
                            frame_id = int(img.GetFrameID())
                        except Exception:
                            frame_id = -1
                        try:
                            timestamp_ns = int(img.GetTimeStamp())
                        except Exception:
                            timestamp_ns = -1

                        saved_idx = saved_counts[i]
                        filename = f"cam{i}_{serial}_frame_{saved_idx:06d}.npy"
                        path = os.path.join(OUTPUT_DIR, filename)

                        # Raw Bayer save: just memcpy the ndarray to disk.
                        # No demosaic, no PNG encoding -> ~1 ms vs 10-15 ms
                        # for the old PNG path. This is what lets us sustain
                        # 300+ Hz without the camera buffer overflowing.
                        # Use np.save (binary .npy) to preserve dtype/shape.
                        arr = img.GetNDArray()
                        np.save(path, arr)

                        saved_counts[i] += 1
                        consecutive_timeouts[i] = 0

                        # Compute mean only every 50 frames - per-frame mean
                        # over 720x360 takes ~1-2 ms which eats into our
                        # 3.33 ms budget at 300 Hz. Sampling is enough to
                        # catch a dark scene without holding up acquisition.
                        mean_px = None
                        if saved_idx % 50 == 0:
                            try:
                                mean_px = float(arr.mean())
                            except Exception:
                                mean_px = None
                            mean_str = "n/a" if mean_px is None else f"{mean_px:.1f}"
                            print(f"  [save] cam{i} {serial}: {filename} "
                                  f"frame_id={frame_id} ts_ns={timestamp_ns} "
                                  f"mean_px={mean_str}")
                            if mean_px is not None and mean_px < DARK_FRAME_MEAN_THRESHOLD:
                                print(f"  [dark] cam{i} {serial}: mean={mean_px:.2f} "
                                      f"-- scene is very dark.")

                    log_rows.append({
                        "camera_index": i,
                        "serial": serial,
                        "saved_frame_index": saved_counts[i] - 1 if not incomplete else -1,
                        "image_frame_id": frame_id,
                        "camera_timestamp_ns": timestamp_ns,
                        "computer_receive_time_iso": receive_iso,
                        "filename": filename,
                        "incomplete_image_status": "incomplete" if incomplete else "ok",
                    })
                finally:
                    try:
                        img.Release()
                    except Exception:
                        pass
    finally:
        print("\n[acquire] ending acquisition")
        for cam in cams:
            try:
                cam.EndAcquisition()
            except PySpin.SpinnakerException as ex:
                print(f"  [warn] EndAcquisition: {ex}")

    return log_rows


def write_sync_log(rows: List[dict]) -> None:
    fieldnames = [
        "camera_index",
        "serial",
        "saved_frame_index",
        "image_frame_id",
        "camera_timestamp_ns",
        "computer_receive_time_iso",
        "filename",
        "incomplete_image_status",
    ]
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[csv] wrote {CSV_PATH} ({len(rows)} rows)")


# ------------------------------------------------------------------
# Post-run analysis: per-frame timestamp diff between cam0 and cam1
# ------------------------------------------------------------------
def analyze_sync_log(csv_path: str = CSV_PATH) -> None:
    """
    Per-camera TimeStamp clocks on Blackfly S are NOT synchronized to each
    other - each starts at Init(). So the absolute diff (t_cam0 - t_cam1)
    is a meaningless offset. What matters is whether that diff stays
    CONSTANT across frames (= same trigger edge driving both) or DRIFTS
    (= different trigger sources, or one missed an edge).

    Metric: jitter = max(diff) - min(diff) across all paired frames.
      * jitter < 0.1 ms (100 us) -> cameras are locked to the same trigger.
      * jitter > 1 ms            -> something is off: dropped frame on
                                    one side, mismatched TriggerSource,
                                    or different generators.

    Also reports per-camera inter-frame intervals so you can verify each
    camera is hitting the expected trigger frequency.
    """
    print("\n[analyze] reading", csv_path)
    if not os.path.exists(csv_path):
        print("  no csv to analyze")
        return

    by_cam_index = {}  # {cam_idx: {saved_frame_index: ts_ns}}
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            try:
                idx = int(row["saved_frame_index"])
                cam = int(row["camera_index"])
                ts = int(row["camera_timestamp_ns"])
            except ValueError:
                continue
            if idx < 0 or ts < 0:
                continue
            by_cam_index.setdefault(cam, {})[idx] = ts

    # Per-camera inter-frame interval
    for cam, frames in sorted(by_cam_index.items()):
        ordered = [frames[k] for k in sorted(frames.keys())]
        if len(ordered) < 2:
            continue
        deltas_ms = [(ordered[i + 1] - ordered[i]) / 1e6
                     for i in range(len(ordered) - 1)]
        mn, mx = min(deltas_ms), max(deltas_ms)
        avg = sum(deltas_ms) / len(deltas_ms)
        hz = 1000.0 / avg if avg > 0 else 0.0
        print(f"  cam{cam}: interframe min={mn:.3f} ms  avg={avg:.3f} ms  "
              f"max={mx:.3f} ms  -> ~{hz:.2f} Hz")

    # Cross-camera jitter on paired frames
    if 0 not in by_cam_index or 1 not in by_cam_index:
        print("  need >=2 cameras for cross-camera sync check; skipping.")
        return
    paired = sorted(set(by_cam_index[0]) & set(by_cam_index[1]))
    if not paired:
        print("  no pairs of (cam0, cam1) frames at the same saved index")
        return

    diffs_ns = [by_cam_index[0][k] - by_cam_index[1][k] for k in paired]
    diffs_ms = [d / 1e6 for d in diffs_ns]
    offset_ms = sum(diffs_ms) / len(diffs_ms)
    jitter_ms = max(diffs_ms) - min(diffs_ms)
    print(f"  cross-cam offset (mean) = {offset_ms:.3f} ms  "
          f"[meaningless absolute - clocks unsynced]")
    print(f"  cross-cam jitter (max-min) = {jitter_ms * 1000:.1f} us "
          f"across {len(paired)} frames")

    if jitter_ms < 0.1:
        print("  -> Jitter < 100 us. Cameras ARE locked to the same trigger.")
    elif jitter_ms < 1.0:
        print("  -> Jitter < 1 ms. Likely same trigger; check for occasional"
              " missed edges.")
    else:
        print("  -> Jitter >= 1 ms. Cameras likely NOT sharing the trigger,"
              " or one dropped frames.")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main() -> int:
    os.makedirs(OUTPUT_DIR, exist_ok=True)   # raw/
    os.makedirs(PNG_DIR, exist_ok=True)      # png/  (kept empty until convert)
    print(f"[trial] writing to {TRIAL_DIR}")

    system = PySpin.System.GetInstance()
    cam_list = system.GetCameras()
    n = cam_list.GetSize()
    print(f"[detect] found {n} camera(s)")
    if n == 0:
        cam_list.Clear()
        system.ReleaseInstance()
        print("[FATAL] No cameras detected. Check USB cables / power.")
        return 1

    cams = [cam_list.GetByIndex(i) for i in range(n)]
    serials = [get_serial(c) for c in cams]
    for i, s in enumerate(serials):
        print(f"  cam{i} serial = {s}")

    rows: List[dict] = []
    try:
        safe_init_with_retry(cams)

        all_ok = True
        for cam, serial in zip(cams, serials):
            ok = configure_camera_for_external_trigger(cam, serial)
            all_ok = all_ok and ok
        if not all_ok:
            print("[warn] one or more cameras failed full configuration; "
                  "continuing anyway so we can still see diagnostics.")

        # Pre-acquisition Line0 diagnostic
        poll_line0_status(cams, serials)

        # Real acquisition
        rows = acquire_frames(cams, serials)

    except PySpin.SpinnakerException as ex:
        print(f"[FATAL] Spinnaker exception: {ex}")
    except KeyboardInterrupt:
        print("\n[abort] interrupted by user")
    finally:
        # Always write whatever we managed to collect
        try:
            if rows:
                write_sync_log(rows)
        except Exception as ex:
            print(f"[warn] could not write sync_log.csv: {ex}")

        # DeInit each camera, then drop ALL references before Clear().
        # PySpin keeps a refcount on each CameraPtr; if any Python name still
        # binds one (including the loop variable `cam`), cam_list.Clear()
        # raises -1004. So: DeInit, null out every reference, gc, then Clear.
        for idx in range(len(cams)):
            try:
                cams[idx].DeInit()
            except Exception as ex:
                print(f"[warn] DeInit: {ex}")
            cams[idx] = None
        cams = None
        cam = None  # in case any earlier loop left this bound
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

    # Only analyze if THIS run actually produced data. Otherwise we'd be
    # reading a stale CSV from a previous successful run and reporting
    # results that don't reflect what just happened.
    if rows:
        analyze_sync_log(CSV_PATH)
    else:
        print("\n[analyze] skipped - no frames captured this run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
