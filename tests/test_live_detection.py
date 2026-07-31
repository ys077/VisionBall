import unittest

from src.infer import merge_detection_candidates


class LiveDetectionTests(unittest.TestCase):
    def test_merge_detection_candidates_keeps_multiple_distinct_balls(self):
        first_boxes = [[0, 0, 20, 20]]
        first_scores = [0.82]
        first_classes = [0]

        second_boxes = [[0, 0, 20, 20], [60, 40, 100, 80]]
        second_scores = [0.74, 0.68]
        second_classes = [0, 0]

        merged_boxes, merged_scores, merged_classes = merge_detection_candidates(
            first_boxes,
            first_scores,
            first_classes,
            second_boxes,
            second_scores,
            second_classes,
            iou_threshold=0.25,
        )

        self.assertEqual(len(merged_boxes), 2)
        self.assertEqual(len(merged_scores), 2)
        self.assertEqual(len(merged_classes), 2)
        self.assertEqual(merged_boxes[1], [60, 40, 100, 80])


if __name__ == "__main__":
    unittest.main()
