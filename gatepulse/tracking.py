from collections import Counter
from dataclasses import dataclass
from math import dist, hypot


@dataclass(frozen=True)
class Detection:
    label: str
    box: tuple[int, int, int, int]
    confidence: float

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Track:
    detection: Detection
    missed: int = 0


class CentroidTracker:
    def __init__(self, max_distance: float, max_missed: int):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: list[Detection]) -> dict[int, Track]:
        centers = [detection.centroid for detection in detections]
        candidates = []
        for track_id, track in self.tracks.items():
            old_center = track.detection.centroid
            for index, detection in enumerate(detections):
                if track.detection.label == detection.label:
                    distance = dist(old_center, centers[index])
                    if distance <= self.max_distance:
                        candidates.append((distance, track.missed, track_id, index))

        matched_tracks = set()
        matched_detections = set()
        for _, _, track_id, index in sorted(candidates):
            if track_id in matched_tracks or index in matched_detections:
                continue
            self.tracks[track_id] = Track(detections[index])
            matched_tracks.add(track_id)
            matched_detections.add(index)

        for track_id in self.tracks.keys() - matched_tracks:
            track = self.tracks[track_id]
            track.missed += 1
            if track.missed > self.max_missed:
                del self.tracks[track_id]

        for index, detection in enumerate(detections):
            if index not in matched_detections:
                self.tracks[self.next_id] = Track(detection)
                self.next_id += 1

        return self.tracks


@dataclass(frozen=True)
class GateLine:
    start: tuple[int, int]
    end: tuple[int, int]

    def __post_init__(self) -> None:
        if self.start == self.end:
            raise ValueError("The gate endpoints must be distinct.")

    @property
    def normal(self) -> tuple[float, float]:
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        length = hypot(dx, dy)
        return dy / length, -dx / length

    def offset(self, point: tuple[float, float]) -> float:
        nx, ny = self.normal
        return (point[0] - self.start[0]) * nx + (point[1] - self.start[1]) * ny

    def contains(self, point: tuple[float, float]) -> bool:
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        projection = (point[0] - self.start[0]) * dx + (point[1] - self.start[1]) * dy
        return 0 <= projection <= dx * dx + dy * dy


class GateCounter:
    def __init__(self, gate: GateLine, deadband: int, capacity: int, in_direction: str):
        self.gate = gate
        self.deadband = deadband
        self.capacity = capacity
        self.in_side = 1 if in_direction == "right" else -1
        self.last_position: dict[int, tuple[tuple[float, float], float]] = {}
        self.counted_ids: set[int] = set()
        self.entries: Counter[str] = Counter()
        self.exits: Counter[str] = Counter()

    def update(self, tracks: dict[int, Track]) -> None:
        for track_id in self.last_position.keys() - tracks.keys():
            del self.last_position[track_id]
        self.counted_ids.intersection_update(tracks)

        for track_id, track in tracks.items():
            if track.missed or track_id in self.counted_ids:
                continue
            x, y = track.detection.centroid
            offset = self.gate.offset((x, y))
            if abs(offset) <= self.deadband:
                continue

            previous = self.last_position.get(track_id)
            self.last_position[track_id] = ((x, y), offset)
            if previous is None:
                continue

            (old_x, old_y), old_offset = previous
            if old_offset * offset >= 0:
                continue

            fraction = old_offset / (old_offset - offset)
            crossing = (old_x + fraction * (x - old_x), old_y + fraction * (y - old_y))
            if self.gate.contains(crossing):
                direction = self.entries if offset * self.in_side > 0 else self.exits
                direction[track.detection.label] += 1
                self.counted_ids.add(track_id)

    @property
    def inside(self) -> int:
        return max(0, self.entries.total() - self.exits.total())

    @property
    def full(self) -> bool:
        return self.inside >= self.capacity
