"""Run GatePulse on the original held-out video with a fixed gate."""

from dataclasses import asdict
from pathlib import Path
import json

import cv2

from gatepulse.__main__ import draw_hud
from gatepulse.detection import FRAME_HEIGHT, FRAME_WIDTH, YoloDetector
from gatepulse.tracking import CentroidTracker, GateCounter, GateLine


def run_holdout(model: Path, source: Path, output: Path) -> dict:
    """Save an annotated video and record detections and crossing counts."""
    cv2.setNumThreads(2)
    output.parent.mkdir(parents=True, exist_ok=True)
    size = (FRAME_WIDTH, FRAME_HEIGHT)
    gate = GateLine((281, 214), (416, 303))
    entry_side = "left"
    detector = YoloDetector(model, (640, 640), confidence=0.35, iou=0.45, coco=False)
    tracker = CentroidTracker(max_distance=80, max_missed=5)
    counter = GateCounter(gate, deadband=8, capacity=20, in_direction=entry_side)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open held-out clip {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    frame_records = []
    try:
        if not writer.isOpened():
            raise RuntimeError(f"Cannot write {output}")
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            detections = detector.detect(raw, output_size=size)
            tracks = tracker.update(detections)
            counter.update(tracks)
            frame = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
            draw_hud(frame, tracks, counter, entry_side)
            writer.write(frame)
            frame_records.append({
                "detections": [asdict(detection) for detection in detections],
                "entries": dict(counter.entries),
                "exits": dict(counter.exits),
            })
    finally:
        cap.release()
        writer.release()
    if not frame_records:
        raise RuntimeError("The held-out video had no readable frames")
    report = {
        "frames": len(frame_records),
        "fps": fps,
        "preview_size": size,
        "gate_endpoints": [gate.start, gate.end],
        "entry_side": entry_side,
        "confidence": 0.35,
        "entries": dict(counter.entries),
        "exits": dict(counter.exits),
        "frame_records": frame_records,
    }
    with output.with_suffix(".json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


def box_iou(first, second):
    left, top, right, bottom = first
    x1, y1, x2, y2 = second
    intersection = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    return intersection / ((right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - intersection)


def summarize_holdout(result, reference):
    """Compare crossings and visually labeled snapshots of the white car."""
    matched = 0
    approach = 0
    redundant_frames = 0
    motorcycle_frames = 0
    rows = []
    for key, truth_box in reference["white_car_boxes"].items():
        index = int(key)
        predictions = result["frame_records"][index]["detections"]
        full_cars = [d for d in predictions if d["label"] == "Car" and box_iou(d["box"], truth_box) >= 0.5]
        on_car = []
        for detection in predictions:
            x1, y1, x2, y2 = detection["box"]
            left, top, right, bottom = truth_box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if left <= cx <= right and top <= cy <= bottom and box_iou(detection["box"], truth_box) >= 0.10:
                on_car.append(detection)
        wrong_class = any(detection["label"] == "Motorcycle" for detection in on_car)
        matched += bool(full_cars)
        approach += bool(full_cars) and index in reference["approach_frames"]
        redundant_frames += len(on_car) > 1
        motorcycle_frames += wrong_class
        rows.append({"frame": index, "car_match": bool(full_cars),
                     "overlapping_boxes": len(on_car), "motorcycle_on_car": wrong_class})
    counts = {direction: {label: result[direction].get(label, 0) for label in ("Car", "Motorcycle")}
              for direction in ("entries", "exits")}
    return {
        "expected_counts": reference["expected"],
        "observed_counts": counts,
        "white_car_matches": matched,
        "white_car_review_frames": len(rows),
        "white_car_approach_matches": approach,
        "white_car_approach_frames": len(reference["approach_frames"]),
        "frames_with_multiple_boxes_on_white_car": redundant_frames,
        "frames_with_motorcycle_prediction_on_white_car": motorcycle_frames,
        "frame_checks": rows,
    }
