"""Reality-view scene model: dead-reckoned ego-motion, an odometry-frame cone tracker and lane memory, turned into one small JSON-ready message per control-loop frame.

Frames: the odometry frame is fixed to where the run started (cm, x right, z forward, heading th in rad, positive = turned right).
The rover frame used in messages is the camera's floor frame from vision/birdseye.py (cm, x right of the lens, z forward of it).
Nothing here feeds back into driving; it only reads what the loop already computed.
"""
import math
from dataclasses import dataclass, field

from control.motor_control import DRIVE_TRIM, FAILSAFE_S, MIN_DRIVE_PWM
from vision.birdseye import floor_to_image
from vision.lane_detection import TRACK_LANE_WIDTH_CM
from vision.obstacles import OBSTACLE_BAND_Y, cone_position

# Ego-motion from motor PWM: calibration placeholders, all in one place.
# Speed: ~110 PWM drives at ~50-65 cm/s on the floor (not separately calibrated).
# Yaw: fitted 2026-12-01 against frame-to-frame tape angle changes over 48 logged runs in runs/rover:
# heading rate ~ YAW_PER_PWM_RADS * (left - right PWM, trim undone), plus a rightward veer when driving straight, and each
# 60 ms spin pulse turns ~0.06 rad (motors coast after the pulse, so spins turn far more than the steady-state rate says).
SPEED_PER_PWM_CMS = 0.52
YAW_PER_PWM_RADS = 0.0017
YAW_BIAS_RADS = 0.035
SPIN_YAW_PER_PULSE_RAD = 0.06
LENS_AHEAD_CM = 12.0          # camera lens ahead of the rover's turning centre
# Cone tracker.
CONE_GATE_CM = 15.0           # association gate at the lens, growing with distance (width-based range is noisier far away)
CONE_GATE_PER_CM = 0.12
CONE_ALPHA = 0.5              # alpha-beta filter: weight of a new measurement in a track's position
CONE_BETA = 0.1               # ... and in its odometry-frame drift velocity (absorbs ego-motion scale error while in view)
CONE_VEL_DECAY = 0.5          # drift velocity kept per frame without a measurement (cones are static)
CONE_MAX_DRIFT_CMS = 30.0
CONE_CONFIRM_HITS = 2
CONE_MAX_MISSES = 4           # in-view frames a confirmed cone may go undetected
CONE_FORGET_BEHIND_CM = 80.0  # remembered cones are dropped once this far behind the lens
CONE_FORGET_S = 12.0
CONE_VIEW_RANGE_CM = (20.5, 200.0)  # floor seen from ~20.5 cm; width-ranged cones fade out past ~2 m
CONE_VIEW_MARGIN_PX = 20
CONE_BOTTOM_MARGIN_PX = 40    # base this close to the band bottom: the reflection is cut, so the box will be clipped
CLIP_MARGIN_PX = 2
BOX_MERGE_OVERLAP = 0.5       # a cone and its floor reflection are separate blobs sharing most of their x extent
# Lane memory.
LANE_SMOOTH = 0.5
LANE_JUMP_CM = 15.0           # a seen tape this far from memory at LANE_REF_Z_CM replaces it instead of blending
LANE_REF_Z_CM = 50.0
LANE_FORGET_S = 2.0
# Sonar: reads ~45-57 cm with nothing ahead (motor noise), so it is only shown when it is close or agrees with a cone.
SONAR_SHOW_BELOW_CM = 35.0
SONAR_CONE_MATCH_CM = 15.0


@dataclass
class Pose:
    """Rover turning-centre pose in the odometry frame."""
    x: float = 0.0
    z: float = 0.0
    th: float = 0.0


def to_world(pose: Pose, x: float, z: float) -> tuple[float, float]:
    """Point in the frame of a body at pose (x right, z forward) -> odometry frame."""
    c, s = math.cos(pose.th), math.sin(pose.th)
    return pose.x + x * c + z * s, pose.z - x * s + z * c


def to_local(pose: Pose, x: float, z: float) -> tuple[float, float]:
    """Odometry-frame point -> frame of a body at pose; inverse of to_world."""
    dx, dz = x - pose.x, z - pose.z
    c, s = math.cos(pose.th), math.sin(pose.th)
    return dx * c - dz * s, dx * s + dz * c


def lens_to_world(pose: Pose, x: float, z: float) -> tuple[float, float]:
    """Camera floor point (cm from the lens) -> odometry frame."""
    return to_world(pose, x, z + LENS_AHEAD_CM)


def world_to_lens(pose: Pose, x: float, z: float) -> tuple[float, float]:
    """Odometry-frame point -> camera floor frame."""
    lx, lz = to_local(pose, x, z)
    return lx, lz - LENS_AHEAD_CM


def drive_to_twist(left: int, right: int, trim: float = DRIVE_TRIM) -> tuple[float, float]:
    """Commanded (left, right) PWM after trim -> (forward speed cm/s, yaw rate rad/s, positive = turning right)."""
    def wheel(pwm, gain):
        return 0.0 if abs(pwm) < MIN_DRIVE_PWM / 2 else pwm / gain
    pl, pr = wheel(left, 1 + trim), wheel(right, 1 - trim)   # undo trim: it only compensates the weaker left side
    v = SPEED_PER_PWM_CMS * (pl + pr) / 2
    w = YAW_PER_PWM_RADS * (pl - pr) + (YAW_BIAS_RADS if v > 0 else 0.0)
    return v, w


class EgoMotion:
    """Dead reckoning from motor commands: each command runs until the next frame, capped at the motor failsafe; a pulsed spin turns a fixed angle in place."""

    def __init__(self, trim: float = DRIVE_TRIM):
        self.trim = trim
        self.pose = Pose()
        self.v = self.w = 0.0
        self._t: float | None = None
        self._active_s: float | None = None

    def advance(self, t: float) -> Pose:
        """Integrate the last command up to time t and return the new pose."""
        if self._t is not None:
            if self._active_s is not None:
                self.pose.th += math.copysign(SPIN_YAW_PER_PULSE_RAD, self.w) if self.w else 0.0
            else:
                self._integrate(self.v, self.w, min(max(t - self._t, 0.0), FAILSAFE_S))
        self._t = t
        return self.pose

    def command(self, left: int, right: int, active_s: float | None = None) -> None:
        """Record the PWM just sent; active_s marks a spin pulse that stopped the motors after that long."""
        self.v, self.w = drive_to_twist(left, right, self.trim)
        self._active_s = active_s

    def _integrate(self, v: float, w: float, dt: float) -> None:
        p = self.pose
        th1 = p.th + w * dt
        if abs(w) < 1e-6:
            p.x += v * dt * math.sin(p.th)
            p.z += v * dt * math.cos(p.th)
        else:
            p.x += v / w * (math.cos(p.th) - math.cos(th1))
            p.z += v / w * (math.sin(th1) - math.sin(p.th))
        p.th = th1


def box_clipped(bbox, frame_shape, band_y=OBSTACLE_BAND_Y, margin: int = CLIP_MARGIN_PX) -> bool:
    """True if a colour blob's box touches the search band's bottom edge or the frame's sides, so its width (and the distance from it) is cut short."""
    h, w = frame_shape[:2]
    x1, _, x2, y2 = bbox
    return y2 >= band_y[1] * h - margin or x1 <= margin or x2 >= w - 1 - margin


def cone_measurements(detections, frame_shape) -> list[tuple[float, float]]:
    """Group a cone's blob with its floor reflection, then range each group from its widest blob like cone_position, skipping groups whose widest blob is clipped."""
    groups: list[list] = []
    for d in sorted(detections, key=lambda d: d.bbox[0]):
        x1, _, x2, _ = d.bbox
        for g in groups:
            gx1, gx2 = min(e.bbox[0] for e in g), max(e.bbox[2] for e in g)
            overlap = min(x2, gx2) - max(x1, gx1)
            if overlap > BOX_MERGE_OVERLAP * min(x2 - x1, gx2 - gx1):
                g.append(d)
                break
        else:
            groups.append([d])
    out = []
    for g in groups:
        widest = max(g, key=lambda d: d.bbox[2] - d.bbox[0])
        if not box_clipped(widest.bbox, frame_shape):
            depth, lateral = cone_position(widest)
            out.append((lateral, depth))
    return out


def cone_in_view(x: float, z: float, frame_shape) -> bool:
    """Whether a cone at this lens-frame floor point should be measurable (inside the frame and band, not near where boxes clip)."""
    if not CONE_VIEW_RANGE_CM[0] <= z <= CONE_VIEW_RANGE_CM[1]:
        return False
    h, w = frame_shape[:2]
    (u, v), = floor_to_image([[x, z]])
    return (CONE_VIEW_MARGIN_PX <= u <= w - CONE_VIEW_MARGIN_PX
            and v <= OBSTACLE_BAND_Y[1] * h - CONE_BOTTOM_MARGIN_PX)


@dataclass
class ConeTrack:
    id: int
    x: float        # odometry frame
    z: float
    t: float        # last measured
    hits: int = 1
    misses: int = 0
    seen: bool = True
    vx: float = 0.0  # odometry-frame drift, cm/s
    vz: float = 0.0

    @property
    def confirmed(self) -> bool:
        return self.hits >= CONE_CONFIRM_HITS


class ConeTracker:
    """Cones held in the odometry frame: greedy nearest-neighbour association with alpha-beta smoothing, confirmed after two hits, dropped after misses in view, and remembered through ego-motion once out of view."""

    def __init__(self):
        self.tracks: list[ConeTrack] = []
        self._next_id = 1
        self._t: float | None = None

    def update(self, measurements, pose: Pose, t: float, frame_shape) -> list[ConeTrack]:
        """measurements are lens-frame (x, z) cm; returns confirmed tracks."""
        dt = 0.0 if self._t is None else max(t - self._t, 0.0)
        self._t = t
        for tr in self.tracks:
            tr.x += tr.vx * dt
            tr.z += tr.vz * dt
        world = [lens_to_world(pose, x, z) for x, z in measurements]
        pairs = []
        for tr in self.tracks:
            lz = world_to_lens(pose, tr.x, tr.z)[1]
            gate = CONE_GATE_CM + CONE_GATE_PER_CM * max(lz, 0.0)
            for j, (mx, mz) in enumerate(world):
                d = math.hypot(tr.x - mx, tr.z - mz)
                if d <= gate:
                    pairs.append((d, tr.id, j, tr))
        pairs.sort(key=lambda p: p[:3])
        used_t, used_m = set(), set()
        for _, tid, j, tr in pairs:
            if tid in used_t or j in used_m:
                continue
            used_t.add(tid)
            used_m.add(j)
            rx, rz = world[j][0] - tr.x, world[j][1] - tr.z
            tr.x += CONE_ALPHA * rx
            tr.z += CONE_ALPHA * rz
            if dt > 0:
                tr.vx += CONE_BETA * rx / dt
                tr.vz += CONE_BETA * rz / dt
                speed = math.hypot(tr.vx, tr.vz)
                if speed > CONE_MAX_DRIFT_CMS:
                    tr.vx, tr.vz = tr.vx * CONE_MAX_DRIFT_CMS / speed, tr.vz * CONE_MAX_DRIFT_CMS / speed
            tr.t, tr.hits, tr.misses, tr.seen = t, tr.hits + 1, 0, True

        kept = []
        for tr in self.tracks:
            if tr.id in used_t:
                kept.append(tr)
                continue
            tr.seen = False
            tr.vx *= CONE_VEL_DECAY
            tr.vz *= CONE_VEL_DECAY
            lx, lz = world_to_lens(pose, tr.x, tr.z)
            if cone_in_view(lx, lz, frame_shape):
                tr.misses += 1
                if tr.misses <= (CONE_MAX_MISSES if tr.confirmed else 0):
                    kept.append(tr)
            elif tr.confirmed and lz > -CONE_FORGET_BEHIND_CM and t - tr.t < CONE_FORGET_S:
                kept.append(tr)
        for j, (mx, mz) in enumerate(world):
            if j not in used_m:
                kept.append(ConeTrack(self._next_id, mx, mz, t))
                self._next_id += 1
        self.tracks = kept
        return [tr for tr in kept if tr.confirmed]


@dataclass
class _RememberedLine:
    p1: tuple[float, float]   # odometry-frame points of the line at lens z = 0 and 100 when stored
    p2: tuple[float, float]
    z_min: float
    z_max: float
    t: float


def _line_to_world(pose: Pose, m: float, b: float) -> tuple:
    return lens_to_world(pose, b, 0.0), lens_to_world(pose, m * 100 + b, 100.0)


def _line_from_world(pose: Pose, p1, p2) -> tuple[float, float]:
    (x1, z1), (x2, z2) = world_to_lens(pose, *p1), world_to_lens(pose, *p2)
    if abs(z2 - z1) < 1e-6:   # turned ~90 degrees to the tape: not representable as x = m*z + b
        return math.inf, math.inf
    m = (x2 - x1) / (z2 - z1)
    return m, x1 - m * z1


class LaneMemory:
    """Ego tape lines held in the odometry frame: smoothed while seen, carried by ego-motion for a few seconds when not."""

    def __init__(self):
        self.lines: dict[str, _RememberedLine] = {}

    def update(self, floor_lines: dict, pose: Pose, t: float) -> dict:
        """floor_lines is LaneAnalysis.floor_lines; returns side -> (m, b, z_min, z_max, seen) in the lens frame."""
        out = {}
        for side in ("left", "right"):
            mem = self.lines.get(side)
            if side in floor_lines:
                m, b, z0, z1 = floor_lines[side]
                if mem is not None:
                    pm, pb = _line_from_world(pose, mem.p1, mem.p2)
                    if math.isfinite(pm) and abs((pm - m) * LANE_REF_Z_CM + pb - b) < LANE_JUMP_CM:
                        m, b = pm + LANE_SMOOTH * (m - pm), pb + LANE_SMOOTH * (b - pb)
                        z0, z1 = mem.z_min + LANE_SMOOTH * (z0 - mem.z_min), mem.z_max + LANE_SMOOTH * (z1 - mem.z_max)
                self.lines[side] = _RememberedLine(*_line_to_world(pose, m, b), z0, z1, t)
                out[side] = (m, b, z0, z1, True)
            elif mem is not None and t - mem.t < LANE_FORGET_S:
                m, b = _line_from_world(pose, mem.p1, mem.p2)
                if math.isfinite(m):
                    out[side] = (m, b, mem.z_min, mem.z_max, False)
            else:
                self.lines.pop(side, None)
        return out


def ego_centre(lines: dict) -> tuple[float, float] | None:
    """Lane centre line (m, b) from the ego tapes, half a lane perpendicular from a lone one."""
    half = TRACK_LANE_WIDTH_CM / 2
    left, right = lines.get("left"), lines.get("right")
    if left and right:
        return (left[0] + right[0]) / 2, (left[1] + right[1]) / 2
    if left:
        return left[0], left[1] + half * math.hypot(1, left[0])
    if right:
        return right[0], right[1] - half * math.hypot(1, right[0])
    return None


CHANGE_STEPS = ("spin_out", "cross", "spin_back")


@dataclass
class SceneState:
    """Everything build_scene carries between frames; one per run."""
    ego: EgoMotion = field(default_factory=EgoMotion)
    cones: ConeTracker = field(default_factory=ConeTracker)
    lanes: LaneMemory = field(default_factory=LaneMemory)
    target_line: tuple | None = None   # odometry-frame points of the lane-change target centre
    frame: int = 0


def lane_lines(lines: dict, left_lane: bool, right_lane: bool) -> dict:
    """Ego tapes plus each neighbouring lane's outer tape, inferred one lane width out when the frame saw a tape there."""
    out = dict(lines)
    for flag, side, name, sign in ((left_lane, "left", "far_left", -1), (right_lane, "right", "far_right", 1)):
        if flag and side in lines:
            m, b, z0, z1, _ = lines[side]
            out[name] = (m, b + sign * TRACK_LANE_WIDTH_CM * math.hypot(1, m), z0, z1, False)
    return out


def gate_sonar(sonar_cm: float | None, cones: list, centre: tuple | None) -> float | None:
    """Sonar reading worth showing: under SONAR_SHOW_BELOW_CM, or within SONAR_CONE_MATCH_CM of a cone in the ego lane; else None."""
    if sonar_cm is None:
        return None
    if sonar_cm < SONAR_SHOW_BELOW_CM:
        return sonar_cm
    m, b = centre or (0.0, 0.0)
    for x, z in cones:
        if z > 0 and abs(x - (m * z + b)) < TRACK_LANE_WIDTH_CM / 2 and abs(sonar_cm - z) <= SONAR_CONE_MATCH_CM:
            return sonar_cm
    return None


def build_scene(state: SceneState, *, t: float, lanes, detections, frame_shape, drive: tuple[int, int],
                active_s: float | None = None, action: str = "", lc_step: str | None = None,
                lane: str | None = None, sonar_cm: float | None = None) -> dict:
    """One reality-view message for a frame perceived at time t, then record the drive command sent after it.

    lanes is the frame's LaneAnalysis, detections its colour-blob Detections, drive the (left, right) PWM sent
    for this frame (after trim) and active_s how long it ran if it was a pulse. Units: cm, rad, lens frame."""
    pose = state.ego.advance(t)
    tracks = state.cones.update(cone_measurements(detections, frame_shape), pose, t, frame_shape)
    lines = state.lanes.update(lanes.floor_lines, pose, t)
    cones = [(c, *world_to_lens(pose, c.x, c.z)) for c in tracks]

    centre = ego_centre(lines)
    changing = lc_step in CHANGE_STEPS
    if changing and state.target_line is None and centre is not None:
        sign = -1 if action == "change_left" or (action != "change_right" and lane == "right") else 1
        m, b = centre
        state.target_line = _line_to_world(pose, m, b + sign * TRACK_LANE_WIDTH_CM * math.hypot(1, m))
    elif not changing:
        state.target_line = None
    path = None
    if state.target_line is not None:
        m, b = _line_from_world(pose, *state.target_line)
        if math.isfinite(m):
            path = {"m": round(m, 3), "b": round(b, 1), "change": True}
    elif centre is not None:
        path = {"m": round(centre[0], 3), "b": round(centre[1], 1), "change": False}
    sonar = gate_sonar(sonar_cm, [(x, z) for _, x, z in cones], centre)

    msg = {
        "t": round(t, 3),
        "frame": state.frame,
        "ego": {"v_cms": round(state.ego.v, 1), "w_rads": round(state.ego.w, 3)},
        "odo": {"x": round(pose.x, 1), "z": round(pose.z, 1), "th": round(pose.th, 3)},
        "lanes": {side: {"m": round(m, 3), "b": round(b, 1), "zmin": round(z0, 1), "zmax": round(z1, 1), "seen": seen}
                  for side, (m, b, z0, z1, seen) in lane_lines(lines, lanes.left_lane_exists, lanes.right_lane_exists).items()},
        "cones": [{"id": c.id, "x": round(x, 1), "z": round(z, 1), "seen": c.seen} for c, x, z in cones],
        "path": path,
        "sonar_cm": None if sonar is None else round(sonar, 1),
        "action": action,
        "lc_step": lc_step,
        "lane": lane,
    }
    state.ego.command(*drive, active_s=active_s)
    state.frame += 1
    return msg
