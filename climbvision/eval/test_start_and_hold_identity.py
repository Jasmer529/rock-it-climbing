"""Regression checks for starting contacts and shared physical holds."""

import unittest

import cv2
import numpy as np

from climbvision.server import analysis, wall


class HoldIdentityTests(unittest.TestCase):
    def test_two_feet_on_one_blob_produce_one_hold(self):
        phases = {
            "left_foot": [{"x": 10, "y": 20, "start_ms": 0, "end_ms": 500}],
            "right_foot": [{"x": 80, "y": 20, "start_ms": 0, "end_ms": 500}],
        }
        holds = analysis.discover_holds(phases, radius_px=28, blobs=[{"x": 0, "y": 0, "w": 100, "h": 40}])
        self.assertEqual(len(holds), 1)
        self.assertTrue(holds[0]["snapped"])
        for limb in phases:
            self.assertEqual(analysis.assign_to_boxes(phases[limb], holds, 0)[0]["hold"], holds[0]["id"])

    def test_nearby_separate_blobs_stay_separate(self):
        phases = {"left_foot": [{"x": 90, "y": 20, "start_ms": 0, "end_ms": 500}],
                  "right_foot": [{"x": 110, "y": 20, "start_ms": 0, "end_ms": 500}]}
        blobs = [{"x": 80, "y": 10, "w": 15, "h": 20}, {"x": 105, "y": 10, "w": 15, "h": 20}]
        holds = analysis.discover_holds(phases, radius_px=28, blobs=blobs)
        self.assertEqual(len(holds), 2)
        self.assertEqual({h["x"] for h in holds}, {80, 105})

    def test_partial_blob_does_not_split_one_hold(self):
        phases = {"left_foot": [{"x": 209, "y": 833, "start_ms": 0, "end_ms": 500}],
                  "right_foot": [{"x": 238, "y": 832, "start_ms": 0, "end_ms": 500}]}
        holds = analysis.discover_holds(phases, radius_px=39, blobs=[{"x": 196, "y": 811, "w": 11, "h": 28}])
        self.assertEqual(len(holds), 1)

    def test_wall_colour_between_close_stops_keeps_two_holds(self):
        image = np.full((100, 140, 3), (150, 190, 215), np.uint8)
        cv2.rectangle(image, (20, 30), (56, 69), (190, 60, 25), -1)
        cv2.rectangle(image, (65, 30), (105, 69), (190, 60, 25), -1)
        phases = {"left_foot": [{"x": 48, "y": 50, "start_ms": 0, "end_ms": 500}],
                  "right_foot": [{"x": 73, "y": 50, "start_ms": 0, "end_ms": 500}]}
        # Even a single oversized colour box must not override the visible wall gap.
        holds = analysis.discover_holds(phases, radius_px=28,
                                        blobs=[{"x": 20, "y": 30, "w": 86, "h": 40}], image=image)
        self.assertEqual(len(holds), 2)
        assigned = {limb: analysis.assign_to_boxes(phs, holds, 28)[0]["hold"] for limb, phs in phases.items()}
        self.assertEqual(len(set(assigned.values())), 2)

    def test_continuous_colour_joins_distant_stops_without_blob(self):
        image = np.full((100, 140, 3), (150, 190, 215), np.uint8)
        cv2.rectangle(image, (20, 30), (105, 69), (190, 60, 25), -1)
        phases = {"left_foot": [{"x": 35, "y": 50, "start_ms": 0, "end_ms": 500}],
                  "right_foot": [{"x": 70, "y": 50, "start_ms": 0, "end_ms": 500}]}
        holds = analysis.discover_holds(phases, radius_px=20, blobs=[], image=image)
        self.assertEqual(len(holds), 1)

    def test_two_tone_wall_uses_local_background(self):
        image = np.full((300, 400, 3), (90, 90, 90), np.uint8)
        image[:, 240:] = (150, 190, 215)
        cv2.rectangle(image, (290, 130), (320, 169), (100, 35, 130), -1)
        cv2.rectangle(image, (330, 130), (360, 169), (100, 35, 130), -1)
        surface = wall.LineSurface(image)
        self.assertEqual(surface.relation((310, 150), (340, 150)), "separate")

    def test_uncertain_grip_does_not_force_long_range_merge(self):
        image = np.full((400, 400, 3), (150, 190, 215), np.uint8)
        cv2.rectangle(image, (150, 150), (260, 260), (100, 35, 130), -1)
        self.assertEqual(wall.LineSurface(image).relation((170, 220), (235, 170)), "same")
        phases = {"left_hand": [{"x": 170, "y": 220, "start_ms": 0, "end_ms": 1000,
                                  "position_uncertain": True}],
                  "right_hand": [{"x": 235, "y": 170, "start_ms": 0, "end_ms": 1000}]}
        holds = analysis.discover_holds(phases, radius_px=52, blobs=[], image=image)
        self.assertEqual(len(holds), 2)

    def test_large_volume_is_a_wall_candidate(self):
        image = np.full((200, 200, 3), 190, np.uint8)
        cv2.rectangle(image, (50, 40), (99, 69), (20, 20, 20), -1)
        blobs = wall.hold_blobs(image)
        self.assertTrue(any(b["x"] <= 50 and b["x"] + b["w"] >= 99 for b in blobs))

    def test_shadow_bridge_does_not_join_two_volumes(self):
        image = np.full((300, 300, 3), 190, np.uint8)
        cv2.rectangle(image, (30, 70), (69, 109), (20, 20, 20), -1)
        cv2.rectangle(image, (100, 70), (149, 109), (20, 20, 20), -1)
        cv2.rectangle(image, (69, 86), (100, 92), (145, 145, 145), -1)
        blobs = wall.hold_blobs(image)
        self.assertTrue(any(b["x"] < 50 and b["x"] + b["w"] < 100 for b in blobs))
        self.assertTrue(any(b["x"] >= 95 and b["x"] + b["w"] >= 149 for b in blobs))


class StartingContactTests(unittest.TestCase):
    @staticmethod
    def pose_with_hand(xs):
        pose = np.full((len(xs), 33, 3), np.nan, np.float32)
        for i, x in enumerate(xs):
            for k in (11, 12):
                pose[i, k] = (50, 20, 1)
            for k in (23, 24):
                pose[i, k] = (50, 120, 1)
            if x is not None:
                for k in (15, 17, 19):
                    pose[i, k] = (x, 50, 1)
        return pose

    def test_short_start_is_contact_but_not_a_move(self):
        time_ms = np.arange(20, dtype=np.int32) * 100
        pose = self.pose_with_hand([10] * 6 + [100] * 14)
        result = analysis.analyse(pose, time_ms, analysis.Params(),
                                  boxes=[{"id": 0, "x": 0, "y": 40, "w": 20, "h": 20},
                                         {"id": 1, "x": 90, "y": 40, "w": 20, "h": 20}])
        self.assertEqual(result.contacts[0]["hold"], 0)
        self.assertEqual(result.contacts[0]["start_ms"], 0)
        self.assertTrue(result.contacts[0]["starting"])
        self.assertEqual([m["to_hold"] for m in analysis.moves(result.contacts)], [1])

    def test_starting_contacts_can_be_disabled(self):
        time_ms = np.arange(20, dtype=np.int32) * 100
        pose = self.pose_with_hand([10] * 6 + [100] * 14)
        result = analysis.analyse(pose, time_ms, analysis.Params(starting_contacts=False),
                                  boxes=[{"id": 0, "x": 0, "y": 40, "w": 20, "h": 20},
                                         {"id": 1, "x": 90, "y": 40, "w": 20, "h": 20}])
        self.assertFalse(any(c.get("starting") for c in result.contacts))
        self.assertEqual([c["hold"] for c in result.contacts], [1])

    def test_missing_initial_pose_does_not_invent_start(self):
        time_ms = np.arange(20, dtype=np.int32) * 100
        pose = self.pose_with_hand([None] * 7 + [100] * 13)
        result = analysis.analyse(pose, time_ms, analysis.Params(),
                                  boxes=[{"id": 1, "x": 90, "y": 40, "w": 20, "h": 20}])
        self.assertFalse(any(c.get("starting") for c in result.contacts))

    def test_brief_starting_pose_does_not_create_hold(self):
        time_ms = np.arange(20, dtype=np.int32) * 100
        pose = self.pose_with_hand([10, 10] + [100] * 18)
        result = analysis.analyse(pose, time_ms, analysis.Params(),
                                  boxes=[{"id": 0, "x": 0, "y": 40, "w": 20, "h": 20},
                                         {"id": 1, "x": 90, "y": 40, "w": 20, "h": 20}])
        self.assertFalse(any(c.get("starting") for c in result.contacts))

    def test_long_start_is_not_duplicated(self):
        time_ms = np.arange(20, dtype=np.int32) * 100
        pose = self.pose_with_hand([10] * 20)
        result = analysis.analyse(pose, time_ms, analysis.Params(),
                                  boxes=[{"id": 0, "x": 0, "y": 40, "w": 20, "h": 20}])
        self.assertEqual(len(result.contacts), 1)
        self.assertTrue(result.contacts[0]["starting"])

    def test_first_still_phase_with_early_wobble_is_starting(self):
        times = np.arange(20, dtype=np.int32) * 100
        xs = [10, 10, 45, 45] + [15] * 16
        xy = np.column_stack([xs, [50] * len(xs)]).astype(float)
        track = analysis.Track(times, xy, np.ones(len(xs), bool), 100.0, True,
                               np.ones(len(xs)))
        phases = analysis.still_phases(track, analysis.Params())
        self.assertEqual(len(phases), 1)
        self.assertEqual(phases[0]["start_ms"], 0)
        self.assertTrue(phases[0]["starting"])

    def test_limb_moving_from_initial_position_is_not_starting(self):
        times = np.arange(20, dtype=np.int32) * 100
        xs = [10, 10, 25, 40, 55, 70, 85] + [100] * 13
        xy = np.column_stack([xs, [50] * len(xs)]).astype(float)
        track = analysis.Track(times, xy, np.ones(len(xs), bool), 100.0, False,
                               np.ones(len(xs)))
        phases = analysis.still_phases(track, analysis.Params())
        self.assertTrue(phases)
        self.assertFalse(any(ph.get("starting") for ph in phases))

    def test_occluded_hand_keeps_visible_grip_location(self):
        times = np.arange(31, dtype=np.int32) * 100
        xy = np.array([(450, 900)] * 11 + [(500, 850)] * 20, np.float64)
        confidence = np.array([0.6] * 11 + [0.1] * 20)
        track = analysis.Track(times, xy, np.ones(len(times), bool), 185.0, True, confidence)
        phases = analysis.still_phases(track, analysis.Params())
        self.assertEqual(len(phases), 1)
        self.assertLess(phases[0]["x"], 470)
        self.assertGreater(phases[0]["y"], 880)


if __name__ == "__main__":
    unittest.main()
