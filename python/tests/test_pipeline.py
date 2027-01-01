import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import prepare_dataset
from src import main as pipeline
from src.trajectory.ball_flight import Ballistics, BallFlightEstimator
from src.utils.homography import CourtCamera
from src.utils.video_utils import original_timing

W, H, FPS = 960, 540, 60
CORNERS = [(0.295, 0.255), (0.705, 0.255), (0.875, 0.865), (0.125, 0.865)]
ROOT = Path(__file__).resolve().parents[1]


def rally():
    """A serve that bounces, comes off the back glass, and is lobbed back: (t, position, speed)."""
    physics = Ballistics(drag=0.18)
    pos, vel = np.array([2.9, 16.6, 1.05]), np.array([2.66, -14.0, 4.68])
    events = []
    frames = []
    step = 1 / (FPS * 4)
    for i in range(int(2.9 * FPS) * 4):
        t = i * step
        if i % 4 == 0:
            frames.append((t, pos.copy(), float(np.linalg.norm(vel)) * 3.6))
        if abs(t - 1.55) < step / 2:
            vel = np.array([-2.02, 11.02, 8.4])
        pos, vel = physics.fly(pos, vel, step)
        if pos[2] <= 0.035 and vel[2] < 0:
            pos[2], vel = 0.035, vel * [0.93, 0.93, -0.74]
            events.append(("ground", t, pos.copy()))
        if pos[1] <= 0.05 and vel[1] < 0:
            pos[1], vel = 0.05, vel * [1, -0.8, 0.95]
            events.append(("back-glass", t, pos.copy()))
    return frames, events


@pytest.fixture(scope="module")
def camera():
    return CourtCamera.from_normalized(CORNERS, W, H)


def test_estimator_finds_impacts_and_speed(camera):
    frames, events = rally()
    flight = BallFlightEstimator(camera)
    rng = np.random.default_rng(1)
    impacts, errors = [], []
    for t, pos, speed in frames:
        impacts += flight.step(t, camera.project(pos) + rng.normal(0, 0.8, 2))
        state = flight.state(t)
        if state and state.speed_sigma_mps < 0.3 * state.speed_mps:
            errors.append(abs(state.speed_mps * 3.6 - speed))

    bounces = [i for i in impacts if i.kind != "racket"]
    assert [b.kind for b in bounces] == [e[0] for e in events]
    for found, (_, t, pos) in zip(bounces, events):
        assert abs(found.time_s - t) < 0.05
        assert np.linalg.norm(found.position - pos) < 0.5
    assert [i.time_s for i in impacts if i.kind == "racket"] == pytest.approx([1.55], abs=0.05)
    assert np.median(errors) < 3


def test_full_pipeline_writes_video_and_reports(tmp_path, camera, monkeypatch):
    video = tmp_path / "rally.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    frames, events = rally()
    for _, pos, _ in frames:
        image = np.full((H, W, 3), (160, 90, 30), np.uint8)
        x, y = camera.project(pos)
        cv2.circle(image, (round(x * 16), round(y * 16)), 6 * 16, (40, 240, 215), -1, cv2.LINE_AA, 4)
        writer.write(image)
    writer.release()

    monkeypatch.chdir(ROOT)
    corners = " ".join(f"{x},{y}" for x, y in CORNERS)
    out = tmp_path / "out" / "result.mp4"
    pipeline.main(["--video", str(video), "--model", "none.pt", "--output", str(out), "--corners", corners])

    report = json.loads(out.with_suffix(".json").read_text())
    assert [b["surface"] for b in report["bounces"]] == [e[0] for e in events]
    assert [s["shot_type"] for s in report["shots"]] == ["Lob"]
    assert 45 < report["peak_speed_kmh"] < 70
    rows = list(csv.DictReader(out.with_suffix(".csv").open()))
    assert len(rows) == len(events) + 1
    annotated = cv2.VideoCapture(str(out))
    assert int(annotated.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)


def make_export(root):
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir()
        (root / split / "images" / "a.jpg").write_bytes(b"x")


def run_prepare(monkeypatch, source, dest):
    monkeypatch.setattr("sys.argv", ["prepare", "--source", str(source), "--dest", str(dest)])
    prepare_dataset.main()


def test_prepare_dataset_copies_and_keeps_unrelated_files(tmp_path, monkeypatch):
    make_export(tmp_path / "export")
    dest = tmp_path / "dataset"
    dest.mkdir()
    (dest / "notes.txt").write_text("keep me")
    run_prepare(monkeypatch, tmp_path / "export", dest)
    assert (dest / "train" / "images" / "a.jpg").exists()
    assert (dest / "notes.txt").read_text() == "keep me"
    assert "test:" not in (dest / "data.yaml").read_text()


@pytest.mark.parametrize("source, dest", [("data", "data"), ("data/export", "data"), ("data", "data/out")])
def test_prepare_dataset_never_deletes_its_source(tmp_path, monkeypatch, source, dest):
    make_export(tmp_path / source)
    with pytest.raises(SystemExit):
        run_prepare(monkeypatch, tmp_path / source, tmp_path / dest)
    assert (tmp_path / source / "train" / "images" / "a.jpg").exists()


def test_repeated_frames_are_removed_and_retimed():
    times = [i / 30 for i in range(120)]
    changes = [0.05 if i % 6 == 0 and i else 1.0 for i in range(120)]
    result = original_timing(times, changes)
    assert result.count(None) == 19
    kept = [t for t in result[6:114] if t is not None]
    assert np.diff(kept) == pytest.approx(1 / 25)


def test_ordinary_timing_is_left_alone():
    times = [i / 30 for i in range(120)]
    changes = [0.1 if i in (7, 30, 31, 55, 90, 104) else 1.0 for i in range(120)]
    assert original_timing(times, changes) == times


def test_professional_rally():
    """Real match footage with hand-marked events; credits are in the fixture."""
    rally = json.loads((ROOT.parent / "tests" / "fixtures" / "realRally.json").read_text(encoding="utf-8"))
    flight = BallFlightEstimator(CourtCamera(rally["corners"], rally["width"], rally["height"]))
    found = [i for _, t, x, y in rally["ball"] for i in flight.step(t, (x, y))]
    correct = 0
    for time, kind in rally["events"]:
        match = next((f for f in found if f.kind == kind and abs(f.time_s - time) < 0.11), None)
        if match:
            found = [f for f in found if f is not match]
            correct += 1
    assert correct >= 17
