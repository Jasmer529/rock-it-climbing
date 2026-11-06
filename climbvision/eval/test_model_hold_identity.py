"""Identity checks for instance masks and colour-line fallback."""
import unittest

import cv2
import numpy as np

from climbvision.server import analysis, hold_model


class ModelHoldIdentityTests(unittest.TestCase):
    def test_distinct_masks_do_not_merge_when_colour_line_is_continuous(self):
        image = np.full((100, 140, 3), (150, 190, 215), np.uint8)
        cv2.rectangle(image, (20, 30), (110, 70), (190, 60, 25), -1)
        blobs = [
            {"x": 20, "y": 30, "w": 36, "h": 40, "source": "model",
             "polygon": [[20, 30], [56, 30], [56, 70], [20, 70]]},
            {"x": 66, "y": 30, "w": 44, "h": 40, "source": "model",
             "polygon": [[66, 30], [110, 30], [110, 70], [66, 70]]},
        ]
        phases = {"left_foot": [{"x": 45, "y": 50, "start_ms": 0, "end_ms": 500}],
                  "right_foot": [{"x": 80, "y": 50, "start_ms": 0, "end_ms": 500}]}
        holds = analysis.discover_holds(phases, radius_px=20, blobs=blobs, image=image)
        self.assertEqual(len(holds), 2)
        assigned = {limb: analysis.assign_to_boxes(items, holds, 15)[0]["hold"]
                    for limb, items in phases.items()}
        self.assertEqual(len(set(assigned.values())), 2)

    def test_two_feet_on_one_mask_share_id(self):
        image = np.full((100, 140, 3), (150, 190, 215), np.uint8)
        blob = {"x": 10, "y": 20, "w": 110, "h": 60, "source": "model",
                "polygon": [[10, 20], [120, 20], [120, 80], [10, 80]]}
        phases = {"left_foot": [{"x": 25, "y": 50, "start_ms": 0, "end_ms": 500}],
                  "right_foot": [{"x": 105, "y": 50, "start_ms": 0, "end_ms": 500}]}
        holds = analysis.discover_holds(phases, radius_px=20, blobs=[blob], image=image)
        self.assertEqual(len(holds), 1)
        self.assertEqual({analysis.assign_to_boxes(items, holds, 0)[0]["hold"]
                          for items in phases.values()}, {holds[0]["id"]})

    def test_model_masks_define_final_boxes_when_colour_blob_covers_both(self):
        image = np.full((100, 140, 3), (190, 60, 25), np.uint8)
        colour = {"x": 20, "y": 30, "w": 90, "h": 40}
        instances = [
            {"x": 20, "y": 30, "w": 36, "h": 40,
             "polygon": [[20, 30], [56, 30], [56, 70], [20, 70]]},
            {"x": 66, "y": 30, "w": 44, "h": 40,
             "polygon": [[66, 30], [110, 30], [110, 70], [66, 70]]},
        ]
        phases = {"left_foot": [{"x": 45, "y": 50, "start_ms": 0, "end_ms": 500}],
                  "right_foot": [{"x": 80, "y": 50, "start_ms": 0, "end_ms": 500}]}
        holds = analysis.discover_holds(phases, radius_px=40, blobs=[colour],
                                        image=image, instances=instances)
        self.assertEqual(len(holds), 2)
        self.assertTrue(all(h.get("source") == "model" for h in holds))
        assigned = {analysis.assign_to_boxes(items, holds, 20)[0]["hold"]
                    for items in phases.values()}
        self.assertEqual(len(assigned), 2)

    def test_mask_shape_wins_when_boxes_overlap(self):
        boxes = [
            {"id": 1, "x": 0, "y": 0, "w": 60, "h": 50, "cx": 30, "cy": 25,
             "polygon": [[0, 0], [25, 0], [25, 50], [0, 50]]},
            {"id": 2, "x": 20, "y": 0, "w": 60, "h": 50, "cx": 50, "cy": 25,
             "polygon": [[35, 0], [80, 0], [80, 50], [35, 50]]},
        ]
        phase = [{"x": 40, "y": 25, "start_ms": 0, "end_ms": 500}]
        self.assertEqual(analysis.assign_to_boxes(phase, boxes, 10)[0]["hold"], 2)

    def test_tile_dedup_keeps_distinct_masks_with_overlapping_boxes(self):
        a = {"x": 0, "y": 0, "w": 50, "h": 50, "confidence": .9,
             "polygon": [[0, 0], [22, 0], [22, 50], [0, 50]]}
        b = {"x": 0, "y": 0, "w": 50, "h": 50, "confidence": .8,
             "polygon": [[28, 0], [50, 0], [50, 50], [28, 50]]}
        self.assertEqual(len(hold_model._deduplicate([a, b])), 2)
        self.assertEqual(len(hold_model._deduplicate([a, {**a, "confidence": .8}])), 1)

    def test_unmatched_stop_cannot_bridge_two_model_instances(self):
        image = np.full((100, 140, 3), (190, 60, 25), np.uint8)
        blobs = [
            {"x": 20, "y": 30, "w": 20, "h": 30, "source": "model",
             "polygon": [[20, 30], [40, 30], [40, 60], [20, 60]]},
            {"x": 65, "y": 30, "w": 20, "h": 30, "source": "model",
             "polygon": [[65, 30], [85, 30], [85, 60], [65, 60]]},
        ]
        phases = {
            "left_hand": [{"x": 52, "y": 45, "start_ms": 0, "end_ms": 1000}],
            "left_foot": [{"x": 35, "y": 45, "start_ms": 0, "end_ms": 800}],
            "right_foot": [{"x": 70, "y": 45, "start_ms": 0, "end_ms": 700}],
        }
        holds = analysis.discover_holds(phases, radius_px=30, blobs=blobs, image=image)
        self.assertEqual(len(holds), 2)


if __name__ == "__main__":
    unittest.main()
