import argparse
from math import isfinite
from pathlib import Path
import sys

import cv2

from .detection import FRAME_HEIGHT, FRAME_WIDTH, CombinedDetector, YoloDetector
from .tracking import CentroidTracker, GateCounter, GateLine, Track


WINDOW = "GatePulse"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GATE_COLOR = (70, 210, 250)
HUD_HEIGHT = 58
VEHICLE_COLORS = {"Car": (125, 225, 100), "Motorcycle": (255, 180, 80)}


class GateSelection:
    def __init__(self, default_direction: str):
        self.default_direction = default_direction
        self.first: tuple[int, int] | None = None
        self.cursor: tuple[int, int] | None = None
        self.gate: GateLine | None = None
        self.in_direction: str | None = None

    def direction_at(self, point: tuple[int, int] | None) -> str | None:
        if self.gate is None or point is None:
            return None
        offset = self.gate.offset(point)
        if abs(offset) < 1:
            return None
        return "right" if offset > 0 else "left"

    @property
    def preview_direction(self) -> str:
        return self.direction_at(self.cursor) or self.default_direction

    def confirm_direction(self) -> None:
        if self.gate is not None and self.in_direction is None:
            self.in_direction = self.preview_direction

    def on_mouse(self, event, x, y, _flags, _userdata):
        if self.in_direction is not None or not (0 <= x < FRAME_WIDTH and 0 <= y < FRAME_HEIGHT):
            return
        self.cursor = (x, y)
        if event == cv2.EVENT_RBUTTONDOWN:
            if self.gate is not None:
                self.gate = None
            else:
                self.first = None
        elif event == cv2.EVENT_LBUTTONDOWN:
            if self.gate is not None:
                self.in_direction = self.direction_at(self.cursor)
            elif self.first is None:
                self.first = self.cursor
            elif self.first != self.cursor:
                start, end = sorted((self.first, self.cursor), key=lambda point: (point[1], point[0]))
                self.gate = GateLine(start, end)

    def draw(self, frame):
        instruction = "Click the first endpoint"
        if self.gate is not None:
            instruction = "Click the entry side  |  Enter accepts arrow  |  Right-click to undo"
            draw_gate(frame, self.gate, self.preview_direction)
        elif self.first is not None:
            instruction = "Click the second endpoint  |  Right-click to undo"
            cv2.circle(frame, self.first, 4, GATE_COLOR, cv2.FILLED, cv2.LINE_AA)
            if self.cursor is not None:
                cv2.line(frame, self.first, self.cursor, GATE_COLOR, 2, cv2.LINE_AA)
        draw_prompt(frame, instruction)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m gatepulse", description="Count cars and motorcycles at a virtual gate.")
    parser.add_argument("--source", default="0", help="Webcam index or video path (default: 0)")
    parser.add_argument("--model", type=Path, default=Path("best.onnx"))
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--coco", action="store_true", help="Use the standard YOLOv8 COCO class IDs")
    models.add_argument("--coco-assist", type=Path, metavar="ONNX",
                        help="Combine --model with a 640 x 640 COCO YOLOv8 detector")
    parser.add_argument("--input-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        default=(640, 640), help="Static ONNX input size (default: 640 640)")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--line-x", type=int, default=320, help="Vertical gate position (default: 320)")
    placement.add_argument("--draw-line", action="store_true", help="Click the gate endpoints and entry side")
    placement.add_argument("--preview", action="store_true", help="Draw a gate on video without a detection model")
    parser.add_argument("--in-direction", choices=("right", "left"), default="right",
                        help="Entry direction for a fixed gate and initial arrow for manual setup (default: right)")
    parser.add_argument("--deadband", type=int, default=8, help="Gate tolerance in pixels")
    parser.add_argument("--capacity", type=int, default=20, help="Parking capacity (default: 20)")
    parser.add_argument("--max-distance", type=float, default=80, help="Maximum tracking jump in pixels")
    parser.add_argument("--max-missed", type=int, default=5, help="Frames a track may go unseen")
    parser.add_argument("--confidence", type=float, default=0.35, help="Minimum detector confidence")
    parser.add_argument("--iou", type=float, default=0.45, help="Overlap threshold for suppressing boxes")
    parser.add_argument("--headless", action="store_true", help="Process without opening a window")
    parser.add_argument("--output", type=Path, help="Save annotated frames to a new MP4 file")
    parser.add_argument("--hide-gate", action="store_true", help="Hide the gate line and arrow while counting")
    args = parser.parse_args(argv)

    if any(size < 32 or size % 32 for size in args.input_size):
        parser.error("--input-size requires positive multiples of 32")
    if args.headless and (args.draw_line or args.preview):
        parser.error("--draw-line and --preview require a display")
    if args.output is not None:
        if args.preview or args.output.suffix.lower() != ".mp4":
            parser.error("--output requires an MP4 path and a counting mode")
        if args.output.exists() or args.output.is_symlink():
            parser.error(f"output already exists: {args.output}")
    if args.deadband < 0:
        parser.error("--deadband cannot be negative")
    if not (args.draw_line or args.preview) and args.deadband >= min(
        args.line_x, FRAME_WIDTH - 1 - args.line_x
    ):
        parser.error("--line-x and --deadband must leave room on both sides of the gate")
    if args.capacity < 1 or not isfinite(args.max_distance) or args.max_distance <= 0:
        parser.error("--capacity and --max-distance must be positive")
    if args.max_missed < 0:
        parser.error("--max-missed cannot be negative")
    if not (0 < args.confidence <= 1 and 0 <= args.iou <= 1):
        parser.error("--confidence must be in (0, 1] and --iou must be in [0, 1]")
    if not args.preview and not args.model.is_file():
        parser.error(f"model file {args.model} is missing. See README.md for ONNX export instructions.")
    if args.coco_assist is not None:
        if args.preview:
            parser.error("--coco-assist requires a counting mode")
        if not args.coco_assist.is_file():
            parser.error(f"COCO model file {args.coco_assist} is missing")
    return args


def build_detector(args: argparse.Namespace) -> YoloDetector | CombinedDetector:
    confidence = max(args.confidence, 0.50) if args.coco_assist is not None else args.confidence
    primary = YoloDetector(args.model, tuple(args.input_size), confidence, args.iou, args.coco)
    if args.coco_assist is None:
        return primary
    pretrained = YoloDetector(args.coco_assist, (640, 640), args.confidence, args.iou, coco=True)
    return CombinedDetector(primary, pretrained)


def draw_prompt(frame, message: str) -> None:
    cv2.rectangle(frame, (0, FRAME_HEIGHT - 35), (FRAME_WIDTH - 1, FRAME_HEIGHT - 1),
                  (24, 24, 24), cv2.FILLED)
    cv2.putText(frame, message, (12, FRAME_HEIGHT - 12), FONT, 0.48,
                (240, 240, 240), 1, cv2.LINE_AA)


def draw_gate(frame, gate: GateLine, in_direction: str) -> None:
    cv2.line(frame, gate.start, gate.end, GATE_COLOR, 2, cv2.LINE_AA)
    nx, ny = gate.normal
    if in_direction == "left":
        nx, ny = -nx, -ny
    x = (gate.start[0] + gate.end[0]) / 2
    y = (gate.start[1] + gate.end[1]) / 2
    start = (round(x - 22 * nx), round(y - 22 * ny))
    end = (round(x + 22 * nx), round(y + 22 * ny))
    cv2.arrowedLine(frame, start, end, GATE_COLOR, 2, cv2.LINE_AA, tipLength=0.3)
    label_x = min(FRAME_WIDTH - 22, max(2, round(x + 30 * nx)))
    label_y = min(FRAME_HEIGHT - 4, max(14, round(y + 30 * ny - 5)))
    cv2.putText(frame, "IN", (label_x, label_y), FONT, 0.45, GATE_COLOR, 1, cv2.LINE_AA)


def draw_hud(frame, tracks: dict[int, Track], counter: GateCounter, in_direction: str,
             *, show_gate: bool = True) -> None:
    if show_gate:
        draw_gate(frame, counter.gate, in_direction)
    for track_id, track in tracks.items():
        if track.missed:
            continue
        x1, y1, x2, y2 = track.detection.box
        color = VEHICLE_COLORS[track.detection.label]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"#{track_id} {track.detection.label}", (x1, max(HUD_HEIGHT + 16, y1 - 6)),
                    FONT, 0.5, color, 2, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (FRAME_WIDTH - 1, HUD_HEIGHT - 1), (24, 24, 24), cv2.FILLED)
    counts = f"IN {counter.entries.total()}    OUT {counter.exits.total()}    INSIDE {counter.inside}/{counter.capacity}"
    cv2.putText(frame, counts, (12, 23), FONT, 0.59, (240, 240, 240), 2, cv2.LINE_AA)
    if counter.full:
        cv2.putText(frame, "PARKING FULL", (460, 23), FONT, 0.58, (85, 100, 255), 2, cv2.LINE_AA)
    for index, (label, color) in enumerate(VEHICLE_COLORS.items()):
        counts = f"{label}  IN {counter.entries[label]}  OUT {counter.exits[label]}"
        cv2.putText(frame, counts, (12 + index * 260, 47), FONT, 0.51, color, 1, cv2.LINE_AA)


def open_recording(path: Path, fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isfinite(fps) or fps <= 0:
        fps = 25.0
    # Reserve the output so another run cannot overwrite it after argument validation.
    with path.open("xb"):
        pass
    try:
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_WIDTH, FRAME_HEIGHT)
        )
        if writer.isOpened():
            return writer
        writer.release()
        raise OSError(f"Could not open video output {path}.")
    except (cv2.error, OSError):
        path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = int(args.source) if args.source.isdecimal() else args.source
    tracker = CentroidTracker(args.max_distance, args.max_missed)
    selection = GateSelection(args.in_direction) if args.draw_line or args.preview else None
    gate = None if selection else GateLine((args.line_x, 0), (args.line_x, FRAME_HEIGHT - 1))
    in_direction = args.in_direction
    counter = None
    capture = None
    writer = None
    window_open = False
    seen_frame = False
    pending_frame = False
    frames = 0

    try:
        detector = None if args.preview else build_detector(args)
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            if isinstance(source, int):
                hint = "Check the camera index and make sure the device is available."
                if sys.platform.startswith("linux"):
                    hint = (
                        f"Check /dev/video{source} and run 'ls -l /dev/v4l/by-id/' "
                        "to find the physical camera index."
                    )
                raise ValueError(f"Could not open webcam index {source}. {hint}")
            raise ValueError(f"Could not open video source {args.source!r}.")

        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            window_open = True
            if selection:
                cv2.setMouseCallback(WINDOW, selection.on_mouse)

        preview_delay = 1
        if args.preview and isinstance(source, str):
            fps = capture.get(cv2.CAP_PROP_FPS)
            if isfinite(fps) and fps >= 1:
                preview_delay = max(1, round(1000 / fps))

        while True:
            if selection:
                gate = selection.gate if selection.in_direction is not None else None
                in_direction = selection.in_direction or args.in_direction
            selecting_file = selection is not None and gate is None and isinstance(source, str)
            if not pending_frame:
                ok, raw_frame = capture.read()
                if not ok:
                    if not seen_frame or isinstance(source, int):
                        raise ValueError(f"Could not read a frame from {args.source!r}.")
                    break
                seen_frame = True
            pending_frame = selecting_file

            frame = cv2.resize(raw_frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
            if gate is not None and detector is not None:
                if counter is None:
                    counter = GateCounter(gate, args.deadband, args.capacity, in_direction)
                    if args.output is not None:
                        writer = open_recording(args.output, capture.get(cv2.CAP_PROP_FPS))
                tracks = tracker.update(
                    detector.detect(raw_frame, output_size=(FRAME_WIDTH, FRAME_HEIGHT))
                )
                counter.update(tracks)
                frames += 1
                if writer is not None or not args.headless:
                    draw_hud(frame, tracks, counter, in_direction, show_gate=not args.hide_gate)
                if writer is not None:
                    writer.write(frame)

            if not args.headless:
                if counter is None:
                    if gate is not None:
                        draw_gate(frame, gate, in_direction)
                        draw_prompt(frame, "Preview  |  R to redraw  |  Q to quit")
                    elif selection:
                        selection.draw(frame)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(30 if selecting_file else preview_delay) & 0xFF
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if selection is not None:
                    if key in (10, 13):
                        selection.confirm_direction()
                    elif args.preview and key == ord("r"):
                        selection = GateSelection(args.in_direction)
                        cv2.setMouseCallback(WINDOW, selection.on_mouse)
    except (cv2.error, OSError, ValueError) as error:
        print(f"GatePulse: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if window_open:
            cv2.destroyAllWindows()

    if counter is None:
        return 0
    status = " | PARKING FULL" if counter.full else ""
    print(
        f"Frames {frames} | IN {counter.entries.total()} | OUT {counter.exits.total()} "
        f"| INSIDE {counter.inside}/{counter.capacity}{status}"
    )
    for label in VEHICLE_COLORS:
        print(f"{label} | IN {counter.entries[label]} | OUT {counter.exits[label]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
