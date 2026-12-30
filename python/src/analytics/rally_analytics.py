from dataclasses import dataclass, asdict
import csv
import json
import math
from pathlib import Path
from typing import Dict, List
from src.analytics.shot_classifier import ShotEvent


@dataclass
class BounceEvent:
    frame: int
    timestamp_s: float
    surface: str
    court_x: float
    court_y: float
    speed_kmh: float
    court_area: str = ""


class RallyAnalytics:
    """Collects rally speed metrics, shot breakdown, and 10x20 bounce density heatmaps."""

    def __init__(self):
        self.speeds_kmh: List[float] = []
        self.peak_kmh = 0.0
        self.bounces: List[BounceEvent] = []
        self.shots: List[ShotEvent] = []

    def record_speed(self, speed_kmh: float, sample: bool = True):
        self.peak_kmh = max(self.peak_kmh, speed_kmh)
        if sample:
            self.speeds_kmh.append(speed_kmh)

    def record_bounce(self, event: BounceEvent):
        self.bounces.append(event)

    def record_shot(self, event: ShotEvent):
        self.shots.append(event)
        self.record_speed(event.speed_kmh, sample=False)

    def build_heatmap_10x20(self) -> List[List[float]]:
        grid = [[0.0 for _ in range(10)] for _ in range(20)]
        for b in self.bounces:
            for r in range(20):
                dy = (r + 0.5) - b.court_y
                if abs(dy) > 2.6:
                    continue
                for c in range(10):
                    dx = (c + 0.5) - b.court_x
                    if abs(dx) > 2.6:
                        continue
                    grid[r][c] += math.exp(-(dx * dx + dy * dy) / 1.45)
        max_v = max((v for row in grid for v in row), default=0.0)
        if max_v > 1e-4:
            grid = [[round(v / max_v, 3) for v in row] for row in grid]
        return grid

    def summary(self) -> dict:
        shot_dist: Dict[str, int] = {}
        for s in self.shots:
            shot_dist[s.shot_type] = shot_dist.get(s.shot_type, 0) + 1
        return {
            "peak_speed_kmh": round(self.peak_kmh, 1),
            "avg_speed_kmh": round(sum(self.speeds_kmh) / len(self.speeds_kmh), 1) if self.speeds_kmh else 0.0,
            "total_bounces": len(self.bounces),
            "total_shots": len(self.shots),
            "shot_distribution": shot_dist,
            "ground_bounces": sum(1 for b in self.bounces if b.surface == "ground"),
            "glass_bounces": sum(1 for b in self.bounces if "glass" in b.surface),
            "heatmap_10x20": self.build_heatmap_10x20(),
            "bounces": [asdict(b) for b in self.bounces],
            "shots": [asdict(s) for s in self.shots],
        }

    def save_json(self, output_path: str):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")

    def save_csv(self, output_path: str):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["event_type", "time_s", "label", "court_x_m", "court_y_m", "speed_kmh", "net_clearance_m", "area"])
            for b in self.bounces:
                writer.writerow(["bounce", round(b.timestamp_s, 2), b.surface, round(b.court_x, 2), round(b.court_y, 2), round(b.speed_kmh, 1), "", b.court_area])
            for s in self.shots:
                writer.writerow(["shot", s.timestamp_s, s.shot_type, "", "", s.speed_kmh, "" if s.net_clearance_m is None else s.net_clearance_m, s.target_area])
