import unittest
from unittest.mock import Mock

import numpy as np

from gatepulse.detection import CUSTOM_LABELS, YoloDetector
from gatepulse.tracking import Detection


class DetectorGeometryTest(unittest.TestCase):
    def test_widescreen_letterbox_maps_back_to_gate_coordinates(self):
        detector = YoloDetector.__new__(YoloDetector)
        detector.width = detector.height = 640
        detector.confidence = 0.35
        detector.iou = 0.45
        detector.labels = CUSTOM_LABELS
        detector.class_count = 2
        detector.net = Mock()
        detector.net.forward.return_value = np.array(
            [320, 320, 160, 90, 0.75, 0.1], dtype=np.float32
        ).reshape(1, 6, 1)

        widescreen = np.zeros((720, 1280, 3), dtype=np.uint8)
        detections = detector.detect(widescreen, output_size=(640, 480))

        self.assertEqual(detections, [Detection("Car", (240, 180, 400, 300), 0.75)])
        blob = detector.net.setInput.call_args.args[0]
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        self.assertAlmostEqual(float(blob[0, 0, 139, 0]), 114 / 255)
        self.assertEqual(blob[0, 0, 140, 0], 0)
        self.assertEqual(blob[0, 0, 499, 0], 0)
        self.assertAlmostEqual(float(blob[0, 0, 500, 0]), 114 / 255)
