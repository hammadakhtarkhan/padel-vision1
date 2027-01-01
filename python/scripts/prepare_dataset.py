import argparse
from pathlib import Path
import shutil


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Roboflow YOLOv8 dataset for PadelVision")
    parser.add_argument("--source", required=True, help="Path to extracted Roboflow YOLOv8 folder")
    parser.add_argument("--dest", default="data/padel_ball_dataset", help="Destination dataset directory")
    return parser.parse_args()


def main():
    args = parse_args()
    src = Path(args.source).resolve()
    dst = Path(args.dest).resolve()

    if src == dst or src in dst.parents or dst in src.parents:
        raise SystemExit(f"Source and destination must be separate folders:\n  {src}\n  {dst}")
    missing = [s for s in ("train", "valid") if not (src / s / "images").is_dir()]
    if missing:
        raise SystemExit(f"{src} is not a YOLOv8 export: missing {', '.join(f'{s}/images' for s in missing)}")

    # Only the split folders are replaced; anything else in the destination is left alone
    splits = [s for s in ("train", "valid", "test") if (src / s / "images").is_dir()]
    for split in ("train", "valid", "test"):
        if (dst / split).exists():
            shutil.rmtree(dst / split)
    for split in splits:
        shutil.copytree(src / split, dst / split)

    keys = {"train": "train", "valid": "val", "test": "test"}
    data_yaml = "".join(f"{keys[s]}: {s}/images\n" for s in splits) + "\nnc: 1\nnames: ['ball']\n"
    (dst / "data.yaml").write_text(data_yaml, encoding="utf-8")
    print(f"Dataset prepared at {dst} with normalized data.yaml.")


if __name__ == "__main__":
    main()
