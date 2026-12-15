import unittest
from unittest.mock import Mock

import numpy as np

from gatepulse.detection import CUSTOM_LABELS, YoloDetector, merge_vehicle_parts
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


class VehiclePartTest(unittest.TestCase):
    def test_merges_observed_car_front_and_motorcycle_fragments(self):
        car = Detection("Car", (239, 208, 365, 295), 0.71)
        car_front = Detection("Car", (358, 228, 408, 296), 0.48)
        motorcycle = Detection("Motorcycle", (272, 221, 341, 287), 0.54)
        motorcycle_front = Detection("Motorcycle", (337, 219, 377, 289), 0.38)

        self.assertEqual(
            merge_vehicle_parts([car, car_front, motorcycle, motorcycle_front]),
            [
                Detection("Car", (239, 208, 408, 296), 0.71),
                Detection("Motorcycle", (272, 219, 377, 289), 0.54),
            ],
        )

    def test_keeps_adjacent_full_vehicles_and_a_nearby_motorcycle(self):
        car = Detection("Car", (100, 100, 250, 185), 0.8)
        next_car = Detection("Car", (247, 100, 400, 185), 0.7)
        motorcycle = Detection("Motorcycle", (232, 120, 275, 184), 0.6)
        contained = Detection("Car", (110, 125, 156, 183), 0.9)

        self.assertEqual(
            merge_vehicle_parts([car, next_car, motorcycle, contained]),
            [car, next_car, motorcycle],
        )
