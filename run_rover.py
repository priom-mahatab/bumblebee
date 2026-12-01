"""Closed-loop rover driver on the Pi: camera -> lane + colour-obstacle detection -> control -> motors."""
import argparse
import time

import cv2

from control.motor_control import (DRIVE_TRIM, SPIN_PULSE_S, Motors, Ultrasonic, lane_change_drive, lane_keep_drive,
                                   trim_drive)
from control.state_machine import Action, DrivingController, LaneChangeController, RoverLaneChange
from runlog import RunLogger
from vision.camera import PiCameraSource
from vision.lane_detection import LANE_PROFILES, LaneTracker, analyze_lanes, forward_tape_cm
from vision.obstacles import cone_position, detect_obstacles

CRUISE_SPEED_MPS = 0.2   # assumed forward speed; dead-reckoned odometry for logging and the stop-sign controller
LOOP_HZ = 15


def main():
    parser = argparse.ArgumentParser(description="Run the rover control loop with logging.")
    parser.add_argument("--no-frames", action="store_true", help="log telemetry only, don't save frames")
    parser.add_argument("--frame-every", type=int, default=1, help="save every Nth frame (default 1)")
    parser.add_argument("--roi", default="rover", choices=sorted(LANE_PROFILES), help="lane profile (default rover)")
    parser.add_argument("--trim", type=float, default=DRIVE_TRIM,
                        help=f"motor imbalance correction, left up / right down by this fraction (default {DRIVE_TRIM}; 0 disables)")
    parser.add_argument("--lane", choices=("left", "right"),
                        help="starting lane; enables sonar-triggered lane changes (off without it)")
    parser.add_argument("--test-change", type=float, metavar="SECONDS",
                        help="with --lane, start one lane change this many seconds in, without an obstacle")
    parser.add_argument("--viz", action="store_true",
                        help="serve the reality view at http://<pi>:PORT/ (read-only: never changes driving)")
    parser.add_argument("--viz-port", type=int, default=8765, help="reality view port (default 8765)")
    parser.add_argument("--viz-camera", action="store_true",
                        help="with --viz, also stream a 320x240 camera inset (costs a JPEG encode per frame)")
    args = parser.parse_args()
    if args.test_change is not None and not args.lane:
        parser.error("--test-change needs --lane")

    cam = PiCameraSource()
    motors = Motors()
    sonar = Ultrasonic()
    lane_change = RoverLaneChange(args.lane) if args.lane else None
    controller = DrivingController(lane_change=LaneChangeController(trigger_closeness=None, trigger_distance_cm=None),
                                   lane_lost_action=Action.STOP)
    tracker = LaneTracker()
    logger = RunLogger(save_frames=not args.no_frames, frame_every=args.frame_every)
    viz = None
    if args.viz:
        from vision.scene import SceneState
        from viz.server import SceneServer
        try:
            viz = {"server": SceneServer(args.viz_port).start(), "state": SceneState(), "failed": False}
            print(f"reality view on port {viz['server'].port}")
        except OSError as e:
            print(f"reality view not started: {e}")
    period = 1.0 / LOOP_HZ
    start = time.monotonic()
    test_pending = args.test_change is not None
    pulsed = False
    try:
        while True:
            t0 = time.monotonic()
            frame = cam.read()
            if pulsed:
                frame = cam.read()
                pulsed = False
            if frame is None:
                continue
            h, w = frame.shape[:2]
            lanes = analyze_lanes(frame, roi=args.roi, tracker=tracker)
            detections = detect_obstacles(frame)
            nearest = max(detections, key=lambda d: d.bbox[2] - d.bbox[0], default=None)
            cone_cm, cone_x_cm = cone_position(nearest) if nearest else (None, None)
            distance_cm = sonar.read_cm()
            odometry_m = CRUISE_SPEED_MPS * (time.monotonic() - start)
            ray_cm = forward_tape_cm(frame, args.roi) if lane_change else None
            now = time.monotonic()

            step_before = lane_change.step if lane_change else None
            if test_pending and now - start >= args.test_change and step_before is None:
                lane_change.begin(now)
                test_pending = False
            change_action = lane_change.update(distance_cm, ray_cm, now) if lane_change else None
            action = change_action or controller.update(
                lane_offset=lanes.offset,
                detections=detections,
                distance_cm=distance_cm,
                frame_width=w,
                frame_height=h,
                odometry_m=odometry_m,
                left_lane_exists=lanes.left_lane_exists,
                right_lane_exists=lanes.right_lane_exists,
                now=now,
            )
            step = lane_change.step if lane_change else None
            if step_before == "spin_back" and step is None:
                tracker = LaneTracker()
            if action is Action.STOP:
                l, r = 0, 0
            elif step not in (None, "aborted"):
                l, r = lane_change_drive(lane_change.direction, step, lanes.offset)
            else:
                l, r = lane_keep_drive(action, lanes.offset)
            l, r = trim_drive(l, r, args.trim)
            motors.drive(l, r)
            if step in ("spin_out", "spin_back") and action is not Action.STOP:
                time.sleep(SPIN_PULSE_S)
                motors.stop()
                pulsed = True

            logger.log({
                "frame": logger.count,
                "t": round(time.monotonic() - start, 3),
                "offset": lanes.offset,
                "left_lane": lanes.left_lane_exists,
                "right_lane": lanes.right_lane_exists,
                "dist_cm": round(distance_cm, 1),
                "obstacles": len(detections),
                "cone_cm": None if cone_cm is None else round(cone_cm, 1),
                "cone_x_cm": None if cone_x_cm is None else round(cone_x_cm, 1),
                "ray_cm": None if ray_cm is None else round(ray_cm, 1),
                "action": action.value,
                "lane": lane_change.current_lane if lane_change else None,
                "lc_step": step,
                "drive_l": l,
                "drive_r": r,
                "odometry_m": round(odometry_m, 3),
            }, frame)
            if viz and not viz["failed"]:
                publish_scene(viz, now - start, lanes, detections, frame, (l, r), pulsed, action, step,
                              lane_change.current_lane if lane_change else None, distance_cm, args.viz_camera)
            cone = "-" if cone_cm is None else f"{cone_cm:.0f}cm@{cone_x_cm:+.0f}"
            print(f"[{logger.count:5d}] offset={lanes.offset} dist={distance_cm:5.1f}cm cone={cone} ray={ray_cm} "
                  f"step={step} -> {action.value:11s} drive=({l},{r})")

            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)
    except KeyboardInterrupt:
        pass
    finally:
        if viz:
            viz["server"].close()
        motors.close()
        sonar.close()
        cam.release()
        logger.close()


def publish_scene(viz, t, lanes, detections, frame, drive, pulsed, action, step, lane, distance_cm, camera):
    """Send this frame to the reality view; any failure disables the view and leaves driving untouched."""
    from vision.scene import build_scene
    try:
        scene = build_scene(viz["state"], t=t, lanes=lanes, detections=detections, frame_shape=frame.shape,
                            drive=drive, active_s=SPIN_PULSE_S if pulsed else None, action=action.value,
                            lc_step=step, lane=lane, sonar_cm=distance_cm)
        jpeg = None
        if camera:
            ok, buf = cv2.imencode(".jpg", cv2.resize(frame, (320, 240)), [cv2.IMWRITE_JPEG_QUALITY, 60])
            jpeg = buf.tobytes() if ok else None
        viz["server"].publish(scene, jpeg)
    except Exception as e:  # noqa: BLE001 - the view must never stop the rover
        viz["failed"] = True
        print(f"reality view disabled: {e!r}")


if __name__ == "__main__":
    main()
