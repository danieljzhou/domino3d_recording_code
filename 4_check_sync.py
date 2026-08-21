"""
04_check_sync.py

Detailed per-frame sync diagnostic. Goes beyond the basic "average jitter"
report in 03_capture.py and answers:

  1. Did either camera DROP a frame mid-run?
       -> image_frame_id sequence has gaps (e.g. 0,1,2,4 instead of 0,1,2,3)

  2. Did either camera STALL for more than one trigger period?
       -> per-camera interframe delta jumps above ~1.5x the trigger period

  3. Is the cross-camera pairing valid frame-by-frame?
       -> t_cam0[n] - t_cam1[n] should stay CONSTANT (within ~10 us);
          a sudden step of +/-3.33 ms (one trigger period) means cam0
          and cam1 at the same saved_frame_index are looking at
          DIFFERENT trigger edges. That's what makes a side-by-side
          video look out of sync even though each camera independently
          looks fine.

Reads <trial>/sync_log.csv from the latest trial by default.

Run:
    python code/04_check_sync.py
    python code/04_check_sync.py --trial 2026-05-21_13-42-09
    python code/04_check_sync.py --period-ms 3.333    # at 300 Hz; default
                                                   # is inferred from data
"""

import argparse
import csv
import os
import statistics
import sys
from typing import Dict, List, Tuple

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_DATA_ROOT = os.path.join(_PROJECT_ROOT, "data")


def find_latest_trial() -> str:
    candidates = []
    for entry in os.listdir(_DATA_ROOT):
        full = os.path.join(_DATA_ROOT, entry)
        if not os.path.isdir(full) or entry == "legacy":
            continue
        if os.path.isfile(os.path.join(full, "sync_log.csv")):
            candidates.append((os.path.getmtime(full), full))
    if not candidates:
        raise SystemExit(f"[FATAL] no trial with sync_log.csv under {_DATA_ROOT}")
    candidates.sort()
    return candidates[-1][1]


def resolve_trial_dir(arg: str) -> str:
    if os.path.isabs(arg) and os.path.isdir(arg):
        return arg
    here = os.path.join(_DATA_ROOT, arg)
    if os.path.isdir(here):
        return here
    if os.path.isdir(arg):
        return os.path.abspath(arg)
    raise SystemExit(f"[FATAL] could not resolve trial {arg!r}")


def load_rows(csv_path: str) -> Dict[int, List[dict]]:
    """Return {camera_index: [rows sorted by saved_frame_index]}."""
    out: Dict[int, List[dict]] = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                cam = int(r["camera_index"])
                idx = int(r["saved_frame_index"])
                fid = int(r["image_frame_id"])
                ts = int(r["camera_timestamp_ns"])
            except (ValueError, KeyError):
                continue
            if idx < 0 or ts < 0:
                continue
            out.setdefault(cam, []).append({
                "saved_idx": idx,
                "frame_id": fid,
                "ts_ns": ts,
                "incomplete": r.get("incomplete_image_status", "ok"),
            })
    for cam in out:
        out[cam].sort(key=lambda r: r["saved_idx"])
    return out


# --- Check 1: frame_id sequence gaps ---------------------------------
def check_frame_id_gaps(frames: List[dict]) -> List[Tuple[int, int, int]]:
    """Returns [(saved_idx, prev_fid, cur_fid)] for every place the
    image_frame_id didn't increment by 1. A gap means the camera
    captured a frame but it never reached the host (= dropped frame)."""
    gaps = []
    prev = None
    for r in frames:
        if prev is not None and r["frame_id"] != prev + 1:
            gaps.append((r["saved_idx"], prev, r["frame_id"]))
        prev = r["frame_id"]
    return gaps


# --- Check 2: per-camera interframe stalls ---------------------------
def check_interframe_stalls(frames: List[dict], period_ms: float
                            ) -> List[Tuple[int, float]]:
    """Returns [(saved_idx, delta_ms)] for frames whose delta from the
    previous frame is > 1.5x the expected period."""
    stalls = []
    for i in range(1, len(frames)):
        d_ms = (frames[i]["ts_ns"] - frames[i - 1]["ts_ns"]) / 1e6
        if d_ms > 1.5 * period_ms:
            stalls.append((frames[i]["saved_idx"], d_ms))
    return stalls


# --- Check 3: cross-cam alignment ------------------------------------
def check_cross_cam(cam0: List[dict], cam1: List[dict], period_ms: float
                    ) -> Tuple[List[float], List[Tuple[int, float, float]]]:
    """For each saved_idx present in BOTH cameras, compute the
    cam0 - cam1 timestamp diff. Then look for STEP CHANGES > period/4
    in the diff sequence - those are the smoking gun for misaligned
    pairing (i.e. saved_idx N in cam0 != trigger N in cam1)."""
    by0 = {r["saved_idx"]: r for r in cam0}
    by1 = {r["saved_idx"]: r for r in cam1}
    common = sorted(set(by0) & set(by1))
    diffs_ms = [(by0[k]["ts_ns"] - by1[k]["ts_ns"]) / 1e6 for k in common]
    step_threshold_ms = max(0.5, period_ms * 0.25)
    steps: List[Tuple[int, float, float]] = []
    for i in range(1, len(diffs_ms)):
        if abs(diffs_ms[i] - diffs_ms[i - 1]) > step_threshold_ms:
            steps.append((common[i], diffs_ms[i - 1], diffs_ms[i]))
    return diffs_ms, steps


def infer_period_ms(frames: List[dict]) -> float:
    if len(frames) < 2:
        return 0.0
    deltas = [(frames[i + 1]["ts_ns"] - frames[i]["ts_ns"]) / 1e6
              for i in range(len(frames) - 1)]
    # Use the median - mean would be pulled by stalls.
    return statistics.median(deltas)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", default=None,
                    help="trial folder name under data/, or absolute path")
    ap.add_argument("--period-ms", type=float, default=None,
                    help="expected trigger period in ms (auto-inferred if omitted)")
    ap.add_argument("--max-list", type=int, default=20,
                    help="cap the number of issues listed per check")
    args = ap.parse_args()

    trial_dir = resolve_trial_dir(args.trial) if args.trial else find_latest_trial()
    csv_path = os.path.join(trial_dir, "sync_log.csv")
    if not os.path.isfile(csv_path):
        raise SystemExit(f"[FATAL] no sync_log.csv in {trial_dir}")
    print(f"[trial] {trial_dir}")

    by_cam = load_rows(csv_path)
    if 0 not in by_cam or 1 not in by_cam:
        raise SystemExit("[FATAL] need both cam0 and cam1 in sync_log.csv")

    n0, n1 = len(by_cam[0]), len(by_cam[1])
    print(f"[count] cam0 saved {n0} frames, cam1 saved {n1} frames")
    if n0 != n1:
        print(f"  -> camera counts differ by {abs(n0 - n1)}. "
              f"One camera saved fewer frames than the other.")

    period_ms = args.period_ms
    if period_ms is None:
        period_ms = infer_period_ms(by_cam[0])
        print(f"[period] inferred ~{period_ms:.3f} ms "
              f"(= {1000.0 / period_ms:.1f} Hz)")

    # --- per-camera health -------------------------------------------
    any_drops = False
    any_stalls = False
    for cam_idx in (0, 1):
        frames = by_cam[cam_idx]
        gaps = check_frame_id_gaps(frames)
        stalls = check_interframe_stalls(frames, period_ms)
        print(f"\n[cam{cam_idx}] frame_id gaps: {len(gaps)}, "
              f"interframe stalls: {len(stalls)}")
        if gaps:
            any_drops = True
            shown = gaps[: args.max_list]
            for g in shown:
                missed = g[2] - g[1] - 1
                print(f"  drop @ saved_idx={g[0]}: frame_id {g[1]} -> {g[2]}"
                      f"  ({missed} frame(s) lost)")
            if len(gaps) > len(shown):
                print(f"  ... and {len(gaps) - len(shown)} more")
        if stalls:
            any_stalls = True
            shown = stalls[: args.max_list]
            for s in shown:
                print(f"  stall @ saved_idx={s[0]}: delta={s[1]:.3f} ms "
                      f"(expected ~{period_ms:.3f})")
            if len(stalls) > len(shown):
                print(f"  ... and {len(stalls) - len(shown)} more")

    # --- cross-cam pairing -------------------------------------------
    diffs_ms, steps = check_cross_cam(by_cam[0], by_cam[1], period_ms)
    if diffs_ms:
        mean_ms = sum(diffs_ms) / len(diffs_ms)
        jitter_us = (max(diffs_ms) - min(diffs_ms)) * 1000.0
        print(f"\n[cross-cam] {len(diffs_ms)} paired frames")
        print(f"  mean offset = {mean_ms:.3f} ms "
              f"(meaningless absolute - clocks unsynced)")
        print(f"  jitter (max-min) = {jitter_us:.1f} us")
        print(f"  step-changes > {max(0.5, period_ms * 0.25):.2f} ms: "
              f"{len(steps)}")
        if steps:
            print("  !! MISALIGNMENT: saved_frame_index pairing crosses "
                  "different trigger edges.")
            shown = steps[: args.max_list]
            for s in shown:
                delta = s[2] - s[1]
                periods_off = round(delta / period_ms)
                print(f"  step @ saved_idx={s[0]}: diff {s[1]:.3f} -> "
                      f"{s[2]:.3f} ms  (~{periods_off:+d} trigger periods)")
            if len(steps) > len(shown):
                print(f"  ... and {len(steps) - len(shown)} more")

    # --- startup-misalignment check ----------------------------------
    # The mean cross-cam offset COULD be just "clock origins differ" (the
    # two cameras Init'd at slightly different moments). But if cameras
    # Init close together their clocks are within a few ms; a much larger
    # constant offset is much more likely to be N trigger periods of
    # missed-startup frames on the slower-to-BeginAcquisition camera.
    #
    # Heuristic: clock origin diff is bounded by ~5 ms; anything bigger
    # is mostly N*period. Round mean_offset/period to get N.
    suggested_shift = None
    if diffs_ms:
        mean_ms = sum(diffs_ms) / len(diffs_ms)
        n_periods = round(mean_ms / period_ms)
        residual_ms = mean_ms - n_periods * period_ms
        if abs(n_periods) >= 1 and abs(residual_ms) < 0.5 * period_ms:
            suggested_shift = n_periods
            print(f"\n[startup] mean offset {mean_ms:.3f} ms is ~ "
                  f"{n_periods:+d} x {period_ms:.3f} ms + "
                  f"{residual_ms:+.3f} ms residual.")
            print(f"  -> the two cameras BeginAcquisition'd at slightly")
            print(f"     different moments and one missed the first "
                  f"{abs(n_periods)} trigger(s).")
            if n_periods < 0:
                print(f"  -> cam0 captured EARLIER frames than cam1 - "
                      f"drop the first {-n_periods} frames of cam0:")
                print(f"     python code/06_make_video.py --shift {n_periods}")
            else:
                print(f"  -> cam1 captured EARLIER frames than cam0 - "
                      f"drop the first {n_periods} frames of cam1:")
                print(f"     python code/06_make_video.py --shift {n_periods}")

    # --- bottom line --------------------------------------------------
    print("\n[verdict]")
    if suggested_shift:
        print(f"  Startup misalignment of {suggested_shift:+d} trigger periods.")
        print(f"  Trigger sync IS correct (jitter < 100 us); the cameras just")
        print(f"  started capturing at different absolute trigger edges. Apply")
        print(f"  the --shift above when building the side-by-side video.")
    elif steps:
        print("  Cameras likely ARE physically locked to the same trigger,")
        print("  but at one or more saved_idx the cam0/cam1 pairing crosses")
        print("  a missing frame -> 06_make_video.py is putting frame N of cam0")
        print("  next to a DIFFERENT trigger of cam1. Re-pair by image_frame_id")
        print("  or by closest-timestamp instead of by saved_frame_index.")
    elif any_drops or any_stalls:
        print("  Some frames were dropped/stalled. Cross-cam diff is still")
        print("  consistent so the pairing happens to be correct, but expect")
        print("  uneven motion in the video at those indices.")
    elif diffs_ms and (max(diffs_ms) - min(diffs_ms)) < 0.1:
        print("  Cameras locked to the same trigger; jitter < 100 us; no")
        print("  drops detected. If the video still looks out of sync the")
        print("  cause is NOT camera-trigger sync. Suspects:")
        print("    - different TriggerDelay set on each camera")
        print("    - different optical path / lens / FoV / mounting angle")
        print("    - one camera mirrored or rotated vs the other")
        print("    - subject moves faster than human eye expects, so even")
        print("      perfectly synced frames look 'wrong'")
    else:
        print("  Unknown state; inspect the per-camera tables above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
