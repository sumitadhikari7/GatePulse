from pathlib import Path

import cv2
import numpy as np

from .tracking import Detection


FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CUSTOM_LABELS = {0: "Car", 1: "Motorcycle"}
COCO_LABELS = {2: "Car", 3: "Motorcycle"}


def is_vehicle_part(whole: Detection, part: Detection) -> bool:
    if whole.label != part.label:
        return False

    left, top, right, bottom = whole.box
    part_left, part_top, part_right, part_bottom = part.box
    width, height = right - left, bottom - top
    part_width, part_height = part_right - part_left, part_bottom - part_top
    area, part_area = width * height, part_width * part_height
    if part_area > 0.80 * area or whole.confidence < 0.60 * part.confidence:
        return False

    overlap_width = max(0, min(right, part_right) - max(left, part_left))
    overlap_height = max(0, min(bottom, part_bottom) - max(top, part_top))
    if overlap_width * overlap_height >= 0.85 * part_area:
        return True

    # A front or rear fragment of a side-on vehicle can sit beside its main box.
    # Require a narrow fragment at one edge with a similar ground contact height.
    min_aspect = 1.35 if whole.label == "Car" else 1.0
    if (
        width < min_aspect * height
        or part_width > 0.62 * width
        or part_width > 0.85 * part_height
        or overlap_height < 0.80 * part_height
        or abs(bottom - part_bottom) > 0.18 * height
        or part.confidence > whole.confidence + 0.08
    ):
        return False

    near_left = part_left < left and abs(part_right - left) <= 0.30 * part_width
    near_right = part_right > right and abs(part_left - right) <= 0.30 * part_width
    return near_left or near_right


def merge_vehicle_parts(detections: list[Detection]) -> list[Detection]:
    def area(detection: Detection) -> int:
        x1, y1, x2, y2 = detection.box
        return (x2 - x1) * (y2 - y1)

    remaining = sorted(enumerate(detections), key=lambda item: area(item[1]), reverse=True)
    vehicles = []
    while remaining:
        (index, whole), *candidates = remaining
        left, top, right, bottom = whole.box
        remaining = []
        for part_index, part in candidates:
            if is_vehicle_part(whole, part):
                x1, y1, x2, y2 = part.box
                left, top = min(left, x1), min(top, y1)
                right, bottom = max(right, x2), max(bottom, y2)
            else:
                remaining.append((part_index, part))
        vehicles.append((index, Detection(whole.label, (left, top, right, bottom), whole.confidence)))
    return [vehicle for _, vehicle in sorted(vehicles)]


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

        return merge_vehicle_parts(detections)


def same_vehicle(preferred: Detection, candidate: Detection) -> bool:
    left, top, right, bottom = preferred.box
    x1, y1, x2, y2 = candidate.box
    overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    preferred_area = (right - left) * (bottom - top)
    candidate_area = (x2 - x1) * (y2 - y1)
    union = preferred_area + candidate_area - overlap
    return (
        overlap >= 0.50 * union
        or overlap >= 0.85 * min(preferred_area, candidate_area)
        or is_vehicle_part(preferred, candidate)
    )


class CombinedDetector:
    def __init__(self, custom: YoloDetector, pretrained: YoloDetector):
        self.custom = custom
        self.pretrained = pretrained

    def detect(
        self, frame: np.ndarray, *, output_size: tuple[int, int] | None = None,
    ) -> list[Detection]:
        pretrained = self.pretrained.detect(frame, output_size=output_size)
        custom = self.custom.detect(frame, output_size=output_size)
        # Use the pretrained car boxes first, then prefer custom motorcycle
        # boxes. Keep unmatched detections from the other model for each class.
        groups = (
            [detection for detection in pretrained if detection.label == "Car"],
            [detection for detection in custom if detection.label == "Motorcycle"],
            [detection for detection in pretrained if detection.label == "Motorcycle"],
            [detection for detection in custom if detection.label == "Car"],
        )
        selected = []
        for group in groups:
            unmatched = [
                candidate for candidate in group
                if not any(same_vehicle(preferred, candidate) for preferred in selected)
            ]
            selected.extend(unmatched)
        return selected
