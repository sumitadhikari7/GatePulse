import unittest

from gatepulse.tracking import CentroidTracker, Detection, GateCounter, GateLine, Track


def vehicle(x, y, label="Car"):
    return Detection(label, (x - 5, y - 5, x + 5, y + 5), 0.9)


class GateTrackingTest(unittest.TestCase):
    vertical_gate = GateLine((320, 0), (320, 479))

    def test_two_cars_keep_ids_and_count_once_through_a_detection_gap(self):
        tracker = CentroidTracker(max_distance=45, max_missed=1)
        counter = GateCounter(self.vertical_gate, deadband=8, capacity=2, in_direction="right")

        counter.update(tracker.update([vehicle(290, 170), vehicle(290, 240)]))
        counter.update(tracker.update([vehicle(320, 240)]))
        self.assertEqual(counter.entries.total(), 0)

        tracks = tracker.update([vehicle(340, 240), vehicle(334, 170)])
        self.assertEqual(tracks[1].detection.centroid, (334, 170))
        self.assertEqual(tracks[2].detection.centroid, (340, 240))
        counter.update(tracks)
        self.assertEqual(counter.entries["Car"], 2)
        self.assertTrue(counter.full)

        counter.update(tracker.update([vehicle(307, 170), vehicle(307, 240)]))
        counter.update(tracker.update([vehicle(335, 170), vehicle(335, 240)]))
        self.assertEqual(counter.entries["Car"], 2)
        self.assertEqual(counter.exits["Car"], 0)

    def test_expired_id_does_not_affect_later_opposite_direction_crossing(self):
        tracker = CentroidTracker(max_distance=45, max_missed=1)
        counter = GateCounter(self.vertical_gate, deadband=8, capacity=1, in_direction="left")

        for detections in (
            [vehicle(335, 230, "Motorcycle")],
            [vehicle(305, 230, "Motorcycle")],
            [],
            [],
            [vehicle(305, 230, "Motorcycle")],
            [vehicle(335, 230, "Motorcycle")],
        ):
            counter.update(tracker.update(detections))

        self.assertEqual(set(tracker.tracks), {2})
        self.assertEqual(counter.counted_ids, {2})
        self.assertEqual(counter.entries["Motorcycle"], 1)
        self.assertEqual(counter.exits["Motorcycle"], 1)
        self.assertEqual(counter.inside, 0)
        self.assertFalse(counter.full)

    def test_diagonal_gate_counts_only_crossings_between_the_endpoints(self):
        gate = GateLine((200, 100), (400, 300))
        counter = GateCounter(gate, deadband=8, capacity=2, in_direction="right")

        counter.update({1: Track(vehicle(280, 200)), 2: Track(vehicle(135, 55))})
        counter.update({1: Track(vehicle(300, 200)), 2: Track(vehicle(165, 55))})
        self.assertEqual(counter.entries.total(), 0)
        counter.update({1: Track(vehicle(320, 200)), 2: Track(vehicle(175, 55))})

        self.assertEqual(counter.entries["Car"], 1)
        self.assertEqual(counter.counted_ids, {1})
