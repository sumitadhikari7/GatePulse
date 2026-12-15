import unittest
from unittest.mock import patch

import numpy as np

from gatepulse.__main__ import draw_hud
from gatepulse.detection import FRAME_HEIGHT, FRAME_WIDTH
from gatepulse.tracking import GateCounter, GateLine


class HudTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        self.counter = GateCounter(GateLine((40, 160), (440, 330)), 8, 10, "left")
        self.counter.entries.update(Car=3, Motorcycle=5)
        self.counter.exits.update(Car=1, Motorcycle=2)

    def test_displays_each_vehicle_class_and_the_gate(self):
        with patch("gatepulse.__main__.draw_gate") as draw_gate, patch("cv2.putText") as draw_text:
            draw_hud(self.frame, {}, self.counter, "left")

        draw_gate.assert_called_once_with(self.frame, self.counter.gate, "left")
        labels = [call.args[1] for call in draw_text.call_args_list]
        self.assertIn("IN 8    OUT 3    INSIDE 5/10", labels)
        self.assertIn("Car  IN 3  OUT 1", labels)
        self.assertIn("Motorcycle  IN 5  OUT 2", labels)

    def test_keeps_the_counts_visible_when_the_gate_is_hidden(self):
        with patch("gatepulse.__main__.draw_gate") as draw_gate, patch("cv2.putText") as draw_text:
            draw_hud(self.frame, {}, self.counter, "left", show_gate=False)

        draw_gate.assert_not_called()
        labels = [call.args[1] for call in draw_text.call_args_list]
        self.assertIn("Car  IN 3  OUT 1", labels)
        self.assertIn("Motorcycle  IN 5  OUT 2", labels)
