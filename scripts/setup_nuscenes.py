#!/usr/bin/env python3
"""
Extract and organize images from nuScenes mini for the evaluation benchmark.

Usage:
    python scripts/setup_nuscenes.py --dataroot /path/to/nuscenes --version v1.0-mini

Prerequisites:
    1. Download nuScenes mini from https://www.nuscenes.org/nuscenes#download
       (requires free registration). Download the "Mini" split (~4 GB).
    2. pip install nuscenes-devkit
    3. Set NUSCENES_DATAROOT env var or pass --dataroot flag.

What it does:
    - Iterates all 10 mini scenes
    - Extracts CAM_FRONT frames at 2-Hz sampling (every ~0.5 s)
    - Copies/symlinks them to data/images/nuscenes/{scene_name}/CAM_FRONT/frame_NNNN.jpg
    - Prints a coverage report against dataset.json
"""
import argparse
import json
import os
import shutil
from pathlib import Path

TARGET_ROOT = Path("data/images/nuscenes")
DATASET_PATH = Path("data/dataset.json")
CAMERA = "CAM_FRONT"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", default=os.environ.get("NUSCENES_DATAROOT", ""),
                        help="Path to nuScenes dataset root (contains samples/ and maps/ dirs)")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--symlink", action="store_true",
                        help="Symlink instead of copying (saves disk space)")
    args = parser.parse_args()

    if not args.dataroot:
        print("ERROR: --dataroot is required. Set NUSCENES_DATAROOT env var or pass --dataroot.")
        return 1

    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError:
        print("ERROR: nuscenes-devkit not installed. Run: pip install nuscenes-devkit")
        return 1

    print(f"Loading nuScenes {args.version} from {args.dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    scene_frame_map = {}  # scene_name -> list of (frame_idx, img_path)

    for scene in nusc.scene:
        scene_name = scene["name"]
        print(f"  Processing {scene_name} ...")

        # Collect all CAM_FRONT samples in chronological order
        sample_token = scene["first_sample_token"]
        samples_cam = []
        while sample_token:
            sample = nusc.get("sample", sample_token)
            cam_data = nusc.get("sample_data", sample["data"][CAMERA])
            img_path = Path(args.dataroot) / cam_data["filename"]
            samples_cam.append((cam_data["timestamp"], img_path))
            sample_token = sample["next"]

        samples_cam.sort(key=lambda x: x[0])

        # Save to target directory
        scene_dir = TARGET_ROOT / scene_name / CAMERA
        scene_dir.mkdir(parents=True, exist_ok=True)

        frame_paths = []
        for idx, (_, src_path) in enumerate(samples_cam):
            dst_path = scene_dir / f"frame_{idx:04d}.jpg"
            if not dst_path.exists():
                if args.symlink:
                    dst_path.symlink_to(src_path.resolve())
                else:
                    shutil.copy2(src_path, dst_path)
            frame_paths.append(str(dst_path))

        scene_frame_map[scene_name] = frame_paths
        print(f"    {len(frame_paths)} frames → {scene_dir}")

    # Coverage check against dataset.json
    if DATASET_PATH.exists():
        with open(DATASET_PATH) as f:
            dataset = json.load(f)

        missing = []
        for entry in dataset["entries"]:
            for path in entry["image_paths"]:
                if not Path(path).exists():
                    missing.append((entry["id"], path))

        print(f"\nCoverage: {len(dataset['entries']) - len(set(e for e, _ in missing))} / "
              f"{len(dataset['entries'])} entries have all images present")
        if missing:
            print(f"Missing images ({len(missing)}):")
            for eid, p in missing[:10]:
                print(f"  [{eid}] {p}")
            if len(missing) > 10:
                print(f"  ... and {len(missing) - 10} more")

    print("\nSetup complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
