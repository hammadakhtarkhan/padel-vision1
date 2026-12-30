from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.video_utils import extract_frames


def main():
    video_dir = ROOT / "data" / "raw_videos"
    output_base = ROOT / "data" / "frames"
    video_dir.mkdir(parents=True, exist_ok=True)
    output_base.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".webm"})
    if not videos:
        print(f"No videos found in {video_dir}. Add .mp4 clips first.")
        return

    total = 0
    for video in videos:
        out_dir = output_base / video.stem
        print(f"Extracting from {video.name} ...")
        count = extract_frames(str(video), str(out_dir), every_n=4, max_frames=400, prefix=video.stem)
        total += count
        print(f"  -> saved {count} frames to {out_dir}")

    print(f"Done. Extracted {total} total frames.")


if __name__ == "__main__":
    main()
