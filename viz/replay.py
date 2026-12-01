"""Replay a logged rover run into the reality view: re-runs lane and cone detection on the saved frames, feeds the logged motor commands, actions and sonar to build_scene, and broadcasts at the logged timing.

Cones are re-detected from the frames rather than taken from the logged cone_cm/cone_x_cm columns: the log keeps only the widest
blob and no box, so the bottom-edge filter can't be applied to it (and older runs have no cone columns). Frames that weren't saved
fall back to the logged cone columns.

    python viz/replay.py runs/rover/20261125_160601 [--speed 2] [--loop] [--port 8765]
    python viz/replay.py runs/rover/20261125_160601 --stats     # no server: time build_scene and size the messages
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from control.motor_control import SPIN_PULSE_S  # noqa: E402
from vision.lane_detection import LaneAnalysis, LaneTracker, analyze_lanes  # noqa: E402
from control.state_machine import Detection  # noqa: E402
from vision.obstacles import CAMERA_CENTER_X_PX, CAMERA_FOCAL_PX, CAMERA_LENS_OFFSET_CM, CONE_WIDTH_CM, detect_obstacles  # noqa: E402
from vision.scene import SceneState, build_scene  # noqa: E402
from viz.server import DEFAULT_PORT, SceneServer  # noqa: E402

CAMERA_JPEG_SIZE = (320, 240)
CAMERA_JPEG_QUALITY = 60


def _num(v):
    return None if v in ("", None) else float(v)


def _str(v):
    return v or None


def logged_cone(row) -> list:
    """A Detection box rebuilt from the logged cone_cm/cone_x_cm columns (inverse of cone_position), for frames that weren't saved."""
    z, x = _num(row.get("cone_cm")), _num(row.get("cone_x_cm"))
    if z is None or x is None:
        return []
    depth = z + CAMERA_LENS_OFFSET_CM
    w, cx = CAMERA_FOCAL_PX * CONE_WIDTH_CM / depth, CAMERA_CENTER_X_PX + x * CAMERA_FOCAL_PX / depth
    return [Detection("obstacle", 1.0, (cx - w / 2, 300, cx + w / 2, 400))]


def camera_jpeg(frame) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.resize(frame, CAMERA_JPEG_SIZE), [cv2.IMWRITE_JPEG_QUALITY, CAMERA_JPEG_QUALITY])
    return buf.tobytes() if ok else b""


def build_run(run_dir: str, roi: str = "rover", camera: bool = True):
    """Every frame of a run as (t, scene, jpeg or None), plus per-frame build_scene seconds."""
    with open(os.path.join(run_dir, "log.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    state, tracker = SceneState(), LaneTracker()
    out, build_s = [], []
    prev_step = None
    for row in rows:
        path = os.path.join(run_dir, "frames", f"{int(row['frame']):05d}.jpg")
        frame = cv2.imread(path) if os.path.exists(path) else None
        if frame is not None:
            lanes = analyze_lanes(frame, roi=roi, tracker=tracker)
            detections = detect_obstacles(frame)
            shape = frame.shape
        else:                                  # run logged with --no-frames (or --frame-every): telemetry only
            lanes, detections, shape = LaneAnalysis(None), logged_cone(row), (480, 640, 3)
        step, action = _str(row.get("lc_step")), row["action"]
        if prev_step == "spin_back" and step is None:
            tracker = LaneTracker()            # as run_rover does once a lane change ends, from the next frame on
        prev_step = step
        pulsed = step in ("spin_out", "spin_back") and action != "stop"
        t0 = time.perf_counter()
        scene = build_scene(state, t=float(row["t"]), lanes=lanes, detections=detections, frame_shape=shape,
                            drive=(int(row["drive_l"]), int(row["drive_r"])),
                            active_s=SPIN_PULSE_S if pulsed else None, action=action, lc_step=step,
                            lane=_str(row.get("lane")), sonar_cm=_num(row.get("dist_cm")))
        build_s.append(time.perf_counter() - t0)
        scene["run"] = os.path.basename(os.path.normpath(run_dir))
        out.append((float(row["t"]), scene, camera_jpeg(frame) if camera and frame is not None else None))
    return out, build_s


def report(run_dir: str, frames, build_s) -> None:
    sizes = sorted(len(json.dumps(s, separators=(",", ":"))) for _, s, _ in frames)
    jpegs = [len(j) for _, _, j in frames if j]
    ms = sorted(1000 * b for b in build_s)
    pct = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    cones = max((len(s["cones"]) for _, s, _ in frames), default=0)
    print(f"{run_dir}: {len(frames)} frames over {frames[-1][0] - frames[0][0]:.1f} s; up to {cones} tracked cones")
    print(f"  build_scene ms: median {pct(ms, .5):.3f}  p95 {pct(ms, .95):.3f}  max {ms[-1]:.3f}")
    print(f"  scene JSON bytes: median {pct(sizes, .5)}  max {sizes[-1]}")
    if jpegs:
        print(f"  camera JPEG bytes: median {sorted(jpegs)[len(jpegs) // 2]}")


def main():
    parser = argparse.ArgumentParser(description="Replay a logged rover run into the reality view.")
    parser.add_argument("run_dir", help="runs/rover/<timestamp> directory with log.csv and frames/")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (default 1)")
    parser.add_argument("--loop", action="store_true", help="start over at the end")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"HTTP/WebSocket port (default {DEFAULT_PORT})")
    parser.add_argument("--no-camera", action="store_true", help="don't send the camera inset")
    parser.add_argument("--roi", default="rover", help="lane profile (default rover)")
    parser.add_argument("--stats", action="store_true", help="print build_scene timing and message sizes, then exit")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")

    frames, build_s = build_run(args.run_dir, args.roi, camera=not args.no_camera)
    if not frames:
        sys.exit(f"{args.run_dir}: log.csv has no rows")
    report(args.run_dir, frames, build_s)
    if args.stats:
        return

    server = SceneServer(args.port).start()
    print(f"reality view: http://localhost:{server.port}/  (Ctrl+C to stop)")
    try:
        while True:
            start, t_first = time.monotonic(), frames[0][0]
            for t, scene, jpeg in frames:
                delay = (t - t_first) / args.speed - (time.monotonic() - start)
                if delay > 0:
                    time.sleep(delay)
                server.publish(scene, jpeg)
            if not args.loop:
                time.sleep(1.0)                 # let the last frame reach viewers
                break
            time.sleep(1.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
