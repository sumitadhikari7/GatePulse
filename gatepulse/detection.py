from pathlib import Path

import cv2
import numpy as np

from .tracking import Detection


FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CUSTOM_LABELS = {0: "Car", 1: "Motorcycle"}
COCO_LABELS = {2: "Car", 3: "Motorcycle"}


class YoloDetector:
    def __init__(
        self, model: Path, input_size: tuple[int, int], confidence: float,
        iou: float, coco: bool,
    ):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.width, self.height = input_size
        self.confidence = confidence
        self.iou = iou
        self.labels = COCO_LABELS if coco else CUSTOM_LABELS
        self.class_count = 80 if coco else 2

    def detect(
        self, frame: np.ndarray, *, output_size: tuple[int, int] | None = None,
    ) -> list[Detection]:
        source_height, source_width = frame.shape[:2]
        scale = min(self.width / source_width, self.height / source_height)
        resized_width = max(1, round(source_width * scale))
        resized_height = max(1, round(source_height * scale))
        left = (self.width - resized_width) // 2
        top = (self.height - resized_height) // 2
        resized = cv2.resize(frame, (resized_width, resized_height))
        padded = cv2.copyMakeBorder(
            resized, top, self.height - resized_height - top,
            left, self.width - resized_width - left,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        self.net.setInput(
            cv2.dnn.blobFromImage(padded, scalefactor=1 / 255, swapRB=True)
        )
        predictions = self.net.forward()
        width, height = output_size or (source_width, source_height)
        return self._decode(predictions, left, top, resized_width / width,
                            resized_height / height, width, height)

    def _decode(
        self, output: np.ndarray, left: int, top: int, scale_x: float,
        scale_y: float, width: int, height: int,
    ) -> list[Detection]:
        if output.ndim != 3 or output.shape[:2] != (1, 4 + self.class_count):
            raise ValueError(
                f"Unexpected ONNX output shape {output.shape}. Export a YOLOv8 "
                "detection model with dynamic=False and nms=False. Use --coco "
                "for the standard 80-class model or a two-class Car/Motorcycle export."
            )

        rows = output[0].T
        probabilities = rows[:, 4:]
        class_ids = probabilities.argmax(axis=1)
        scores = probabilities.max(axis=1)
        selected = np.isfinite(rows[:, :4]).all(axis=1) & np.isfinite(scores)
        selected &= scores >= self.confidence
        selected &= np.isin(class_ids, list(self.labels))

        detections = []
        for class_id, label in self.labels.items():
            candidates = np.flatnonzero(selected & (class_ids == class_id))
            if not candidates.size:
                continue

            centers = rows[candidates, :2]
            half_sizes = rows[candidates, 2:4] / 2
            offset = np.array([left, top])
            scale = np.array([scale_x, scale_y])
            limit = np.array([width - 1, height - 1])
            upper_left = ((centers - half_sizes - offset) / scale).clip(0, limit)
            lower_right = ((centers + half_sizes - offset) / scale).clip(0, limit)
            upper_left = np.rint(upper_left).astype(int)
            lower_right = np.rint(lower_right).astype(int)
            sizes = lower_right - upper_left
            valid = (sizes > 0).all(axis=1)
            boxes = np.column_stack((upper_left[valid], sizes[valid])).tolist()
            confidences = scores[candidates[valid]].tolist()
            if not boxes:
                continue

            kept = cv2.dnn.NMSBoxes(boxes, confidences, 0.0, self.iou)
            for index in kept:
                x, y, box_width, box_height = boxes[index]
                detections.append(Detection(
                    label, (x, y, x + box_width, y + box_height), confidences[index]
                ))

        return detections
