"""Unit tests for the reality-view scene model: python -m unittest discover tests"""
import math
import unittest

import numpy as np

from control.state_machine import Detection
from vision.birdseye import floor_to_image
from vision.lane_detection import LaneAnalysis
from vision.obstacles import CAMERA_CENTER_X_PX, CAMERA_FOCAL_PX, CAMERA_LENS_OFFSET_CM, CONE_WIDTH_CM
from vision.scene import (LENS_AHEAD_CM, SPEED_PER_PWM_CMS, SPIN_YAW_PER_PULSE_RAD, YAW_BIAS_RADS, ConeTracker, EgoMotion, LaneMemory, Pose, SceneState,
                          box_clipped, build_scene, cone_measurements, drive_to_twist, gate_sonar, lens_to_world, to_local,
                          to_world, world_to_lens)

SHAPE = (480, 640, 3)


def cone_box(x_cm, z_cm, top=300, bottom=400):
    """Detection box a cone at lens-frame (x, z) would give, by inverting cone_position."""
    depth = z_cm + CAMERA_LENS_OFFSET_CM
    w = CAMERA_FOCAL_PX * CONE_WIDTH_CM / depth
    cx = CAMERA_CENTER_X_PX + x_cm * CAMERA_FOCAL_PX / depth
    return Detection("obstacle", 1.0, (cx - w / 2, top, cx + w / 2, bottom))


class TransformTests(unittest.TestCase):
    def test_round_trip(self):
        pose = Pose(12.0, -40.0, 0.7)
        for x, z in [(0, 0), (5, 30), (-20, 100), (33.3, -12)]:
            wx, wz = to_world(pose, x, z)
            self.assertTrue(np.allclose(to_local(pose, wx, wz), (x, z)))
            self.assertTrue(np.allclose(world_to_lens(pose, *lens_to_world(pose, x, z)), (x, z)))

    def test_heading_positive_is_right(self):
        pose = Pose(0, 0, math.pi / 2)            # turned 90 degrees right
        self.assertTrue(np.allclose(to_world(pose, 0, 10), (10, 0)))   # forward now points to +x
        self.assertTrue(np.allclose(to_world(pose, 10, 0), (0, -10)))  # right now points backwards

    def test_lens_is_ahead_of_turning_centre(self):
        self.assertTrue(np.allclose(lens_to_world(Pose(), 0, 0), (0, LENS_AHEAD_CM)))


class EgoMotionTests(unittest.TestCase):
    def test_twist(self):
        v, w = drive_to_twist(110, 110, trim=0)
        self.assertAlmostEqual(v, 110 * SPEED_PER_PWM_CMS)
        self.assertAlmostEqual(w, YAW_BIAS_RADS)                    # straight commands still veer right
        self.assertLess(drive_to_twist(70, 150, trim=0)[1], 0)
        self.assertGreater(drive_to_twist(150, 70, trim=0)[1], 0)    # more left = turning right
        v, w = drive_to_twist(105, -105, trim=0)
        self.assertAlmostEqual(v, 0)
        self.assertGreater(w, 0)
        self.assertEqual(drive_to_twist(20, 20, trim=0), (0.0, 0.0))  # below stall

    def test_trim_is_undone(self):
        v, w = drive_to_twist(round(100 * 1.1), round(100 * 0.9), trim=0.1)
        self.assertAlmostEqual(w, YAW_BIAS_RADS, places=6)
        self.assertAlmostEqual(v, 100 * SPEED_PER_PWM_CMS)

    def test_straight_then_command_applies_next_interval(self):
        ego = EgoMotion(trim=0)
        ego.advance(0.0)
        ego.command(100, 100)
        self.assertEqual(ego.pose.z, 0)                  # a command moves the rover only after it is sent
        ego.advance(0.25)
        self.assertAlmostEqual(ego.pose.z, 100 * SPEED_PER_PWM_CMS * 0.25, places=2)
        self.assertAlmostEqual(ego.pose.th, YAW_BIAS_RADS * 0.25)

    def test_arc_matches_fine_integration(self):
        ego = EgoMotion(trim=0)
        ego.advance(0.0)
        ego.command(150, 70)
        ego.advance(0.4)
        v, w = drive_to_twist(150, 70, trim=0)
        x = z = th = 0.0
        for _ in range(4000):
            x += v * 1e-4 * math.sin(th); z += v * 1e-4 * math.cos(th); th += w * 1e-4
        self.assertTrue(np.allclose((ego.pose.x, ego.pose.z, ego.pose.th), (x, z, th), atol=1e-2))

    def test_pulse_and_failsafe_limit_motion(self):
        ego = EgoMotion(trim=0)
        ego.advance(0.0)
        ego.command(105, -105, active_s=0.06)
        ego.advance(0.2)
        self.assertAlmostEqual(ego.pose.th, SPIN_YAW_PER_PULSE_RAD)    # spin right in place
        self.assertEqual((ego.pose.x, ego.pose.z), (0, 0))
        ego.command(-105, 105, active_s=0.06)
        ego.advance(0.4)
        self.assertAlmostEqual(ego.pose.th, 0)
        ego = EgoMotion(trim=0)
        ego.advance(0.0)
        ego.command(100, 100)
        ego.advance(3.0)                                  # loop stalled: the motor failsafe cut drive at 0.5 s
        self.assertAlmostEqual(ego.pose.th, YAW_BIAS_RADS * 0.5)


class BottomEdgeFilterTests(unittest.TestCase):
    def test_clipped_boxes(self):
        self.assertFalse(box_clipped((200, 300, 280, 400), SHAPE))
        self.assertTrue(box_clipped((351, 337, 452, 456), SHAPE))   # reflection cut at the band bottom (0.95 h)
        self.assertTrue(box_clipped((488, 240, 640, 350), SHAPE))   # cut by the right frame edge
        self.assertTrue(box_clipped((0, 300, 60, 400), SHAPE))

    def test_cone_and_reflection_merge_and_widest_ranges(self):
        cone = Detection("obstacle", 1.0, (334, 240, 486, 338))
        refl = Detection("obstacle", 1.0, (351, 337, 452, 456))
        (x, z), = cone_measurements([cone, refl], SHAPE)
        self.assertAlmostEqual(z, CAMERA_FOCAL_PX * CONE_WIDTH_CM / 152 - CAMERA_LENS_OFFSET_CM, places=3)

    def test_widest_blob_clipped_is_dropped(self):
        close = Detection("obstacle", 1.0, (250, 300, 400, 456))
        self.assertEqual(cone_measurements([close], SHAPE), [])
        side = Detection("obstacle", 1.0, (583, 240, 640, 336))
        self.assertEqual(cone_measurements([side], SHAPE), [])

    def test_separate_cones_stay_separate(self):
        a, b = cone_box(-30, 150), cone_box(30, 150)
        self.assertEqual(len(cone_measurements([a, b], SHAPE)), 2)


class ConeTrackerTests(unittest.TestCase):
    def test_confirm_after_two_hits(self):
        tr = ConeTracker()
        self.assertEqual(tr.update([(0, 100)], Pose(), 0.0, SHAPE), [])
        out = tr.update([(1, 101)], Pose(), 0.1, SHAPE)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].seen)

    def test_single_false_positive_is_dropped(self):
        tr = ConeTracker()
        tr.update([(0, 100)], Pose(), 0.0, SHAPE)
        tr.update([], Pose(), 0.1, SHAPE)
        self.assertEqual(tr.tracks, [])

    def test_track_stays_fixed_in_odometry_while_rover_drives(self):
        tr = ConeTracker()
        pose = Pose()
        for k in range(5):
            pose = Pose(0, 10 * k, 0)
            out = tr.update([(5, 120 - 10 * k)], pose, 0.1 * k, SHAPE)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].id, 1)
        self.assertTrue(np.allclose((out[0].x, out[0].z), lens_to_world(Pose(), 5, 120)))

    def test_remembered_out_of_view_until_behind(self):
        tr = ConeTracker()
        for k in range(3):
            tr.update([(20, 60)], Pose(), 0.1 * k, SHAPE)
        out = tr.update([], Pose(0, 50, 0), 0.5, SHAPE)        # now 10 cm ahead of the lens: below the view
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0].seen)
        self.assertEqual(len(tr.update([], Pose(0, 120, 0), 1.0, SHAPE)), 1)   # 60 cm behind: kept
        self.assertEqual(tr.update([], Pose(0, 160, 0), 1.5, SHAPE), [])        # 100 cm behind: dropped

    def test_confirmed_cone_dropped_after_misses_in_view(self):
        tr = ConeTracker()
        tr.update([(0, 100)], Pose(), 0.0, SHAPE)
        tr.update([(0, 100)], Pose(), 0.1, SHAPE)
        for k in range(4):
            self.assertEqual(len(tr.update([], Pose(), 0.2 + k * 0.1, SHAPE)), 1)
        self.assertEqual(tr.update([], Pose(), 1.0, SHAPE), [])

    def test_drift_from_ego_motion_error_is_absorbed_while_in_view(self):
        tr = ConeTracker()
        for k in range(12):                                   # ego-motion says the rover is still; the cone creeps 5 cm/frame
            out = tr.update([(0, 150 - 5 * k)], Pose(), 0.1 * k, SHAPE)
        _, z_meas = lens_to_world(Pose(), 0, 150 - 5 * 11)
        self.assertLess(abs(out[0].z - z_meas), 3.0)           # alpha-beta keeps up; position-only smoothing would lag ~5 cm
        self.assertLess(out[0].vz, 0)

    def test_two_cones_associate_to_nearest(self):
        tr = ConeTracker()
        tr.update([(-20, 100), (20, 100)], Pose(), 0.0, SHAPE)
        out = tr.update([(21, 99), (-19, 101)], Pose(), 0.1, SHAPE)
        by_id = {c.id: c for c in out}
        self.assertLess(by_id[1].x, 0)
        self.assertGreater(by_id[2].x, 0)


class LaneMemoryTests(unittest.TestCase):
    def test_line_carried_by_ego_motion(self):
        mem = LaneMemory()
        mem.update({"left": (0.0, -20.0, 30, 100)}, Pose(), 0.0)
        out = mem.update({}, Pose(0, 30, 0), 0.5)               # drove 30 cm straight: same line in the lens frame
        m, b, _, _, seen = out["left"]
        self.assertFalse(seen)
        self.assertAlmostEqual(m, 0)
        self.assertAlmostEqual(b, -20)
        out = mem.update({}, Pose(0, 30, 0.1), 0.6)              # turned right: a parallel tape now runs to the left
        self.assertLess(out["left"][0], 0)
        self.assertEqual(mem.update({}, Pose(), 4.0), {})


class SonarGateTests(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(gate_sonar(30.0, [], None), 30.0)               # close: always shown
        self.assertIsNone(gate_sonar(50.0, [], None))                    # motor-noise band with nothing tracked
        self.assertEqual(gate_sonar(50.0, [(3.0, 60.0)], (0.0, 0.0)), 50.0)   # agrees with an in-lane cone
        self.assertIsNone(gate_sonar(50.0, [(35.0, 55.0)], (0.0, 0.0)))  # cone is in the next lane
        self.assertIsNone(gate_sonar(50.0, [(0.0, 90.0)], (0.0, 0.0)))   # cone much farther than the reading
        self.assertIsNone(gate_sonar(None, [(0.0, 50.0)], None))


class BuildSceneTests(unittest.TestCase):
    def test_message_shape_and_size(self):
        import json
        state = SceneState()
        lanes = LaneAnalysis(0.0, floor_lines={"left": (0.0, -20.5, 30.0, 110.0), "right": (0.0, 20.5, 30.0, 110.0)})
        msg = None
        for k in range(3):
            msg = build_scene(state, t=0.1 * k, lanes=lanes, detections=[cone_box(0, 150 - 5 * k)], frame_shape=SHAPE,
                              drive=(0, 0), action="forward", sonar_cm=200.0)
        self.assertEqual(msg["path"], {"m": 0.0, "b": 0.0, "change": False})
        self.assertEqual(len(msg["cones"]), 1)
        self.assertEqual(set(msg), {"t", "frame", "ego", "odo", "lanes", "cones", "path", "sonar_cm", "action", "lc_step", "lane"})
        self.assertEqual(set(msg["ego"]), {"v_cms", "w_rads"})
        self.assertEqual(set(msg["lanes"]["left"]), {"m", "b", "zmin", "zmax", "seen"})
        self.assertIsNone(msg["sonar_cm"])
        self.assertLess(len(json.dumps(msg, separators=(",", ":"))), 600)

    def test_neighbour_tapes_inferred(self):
        lanes = LaneAnalysis(0.0, right_lane_exists=True,
                             floor_lines={"left": (0.0, -20.5, 30.0, 110.0), "right": (0.0, 20.5, 30.0, 110.0)})
        msg = build_scene(SceneState(), t=0, lanes=lanes, detections=[], frame_shape=SHAPE, drive=(0, 0))
        self.assertEqual(msg["lanes"]["far_right"]["b"], 61.5)
        self.assertFalse(msg["lanes"]["far_right"]["seen"])
        self.assertNotIn("far_left", msg["lanes"])

    def test_lane_change_target_is_one_lane_over(self):
        state = SceneState()
        lanes = LaneAnalysis(0.0, floor_lines={"left": (0.0, -20.5, 30.0, 110.0), "right": (0.0, 20.5, 30.0, 110.0)})
        msg = build_scene(state, t=0, lanes=lanes, detections=[], frame_shape=SHAPE, drive=(0, 0),
                          action="change_left", lc_step="spin_out", lane="right")
        self.assertEqual(msg["path"]["b"], -41.0)
        self.assertTrue(msg["path"]["change"])


if __name__ == "__main__":
    unittest.main()
