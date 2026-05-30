#!/usr/bin/env python3
"""
Extract and organize images from nuScenes for the evaluation benchmark.

By default this only materializes the scenes that ``data/dataset.json`` actually
references (10 scenes for AD-VQA60), symlinks instead of copying (the trainval
``samples/`` dir is ~60 GB), and reads the dataroot/version from sensible
defaults so it works out of the box on this machine.

Usage:
    # Uses defaults: dataroot=/p0/data_ssd/matthew/nuscenes, version=v1.0-trainval,
    # only the scenes in data/dataset.json, symlinks.
    python scripts/setup_nuscenes.py

    # Override dataroot / version
    python scripts/setup_nuscenes.py --dataroot /path/to/nuscenes --version v1.0-mini

    # Copy files instead of symlinking
    python scripts/setup_nuscenes.py --copy

    # Extract extra cameras (default is CAM_FRONT only)
    python scripts/setup_nuscenes.py --cameras CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT

What it does:
    - Loads the requested nuScenes version once.
    - For each scene referenced by dataset.json (or --scenes), walks its keyframes
      in chronological order and links each camera frame to
      data/images/nuscenes/{scene_name}/{CAMERA}/frame_NNNN.jpg
      (frame index == keyframe index, matching the dataset's image_paths).
    - Prints a coverage report against dataset.json.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

DEFAULT_DATAROOT = os.environ.get("NUSCENES_DATAROOT", "/p0/data_ssd/matthew/nuscenes")
DEFAULT_VERSION = os.environ.get("NUSCENES_VERSION", "v1.0-trainval")
TARGET_ROOT = Path("data/images/nuscenes")
DATASET_PATH = Path("data/dataset.json")


def scenes_from_dataset() -> set:
    if not DATASET_PATH.exists():
        return set()
    with open(DATASET_PATH) as f:
        dataset = json.load(f)
    return {e["nuscenes_scene_name"] for e in dataset["entries"] if e.get("nuscenes_scene_name")}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataroot", default=DEFAULT_DATAROOT,
                        help=f"nuScenes root containing samples/ (default: {DEFAULT_DATAROOT})")
    parser.add_argument("--version", default=DEFAULT_VERSION,
                        help=f"nuScenes version table (default: {DEFAULT_VERSION})")
    parser.add_argument("--cameras", nargs="+", default=["CAM_FRONT"],
                        help="Camera channels to extract (default: CAM_FRONT)")
    parser.add_argument("--scenes", nargs="+", default=None,
                        help="Scene names to extract (default: those in dataset.json)")
    parser.add_argument("--copy", action="store_true",
                        help="Copy image files instead of symlinking (uses disk space)")
    parser.add_argument("--all-scenes", action="store_true",
                        help="Extract every scene in the version (ignores dataset filter)")
    args = parser.parse_args()

    if not args.dataroot or not Path(args.dataroot).exists():
        print(f"ERROR: dataroot not found: {args.dataroot!r}. "
              f"Set NUSCENES_DATAROOT or pass --dataroot.")
        return 1

    try:
        from nuscenes.nuscenes import NuScenes
    except ImportError:
        print("ERROR: nuscenes-devkit not installed. Run: pip install nuscenes-devkit")
        return 1

    wanted = None
    if not args.all_scenes:
        wanted = set(args.scenes) if args.scenes else scenes_from_dataset()
        if not wanted:
            print("WARNING: no target scenes resolved from dataset.json; extracting all scenes.")
            wanted = None

    print(f"Loading nuScenes {args.version} from {args.dataroot} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    print(f"  loaded {len(nusc.scene)} scenes.")

    if wanted is not None:
        scenes = [s for s in nusc.scene if s["name"] in wanted]
        found = {s["name"] for s in scenes}
        missing = wanted - found
        print(f"  extracting {len(scenes)}/{len(wanted)} requested scenes.")
        if missing:
            print(f"  WARNING: requested scenes NOT in {args.version}: {sorted(missing)}")
    else:
        scenes = list(nusc.scene)

    dataroot = Path(args.dataroot)
    total_links = 0
    for scene in scenes:
        scene_name = scene["name"]

        # Walk keyframes (samples) in chronological order via the next pointers.
        sample_token = scene["first_sample_token"]
        samples = []
        while sample_token:
            samples.append(nusc.get("sample", sample_token))
            sample_token = samples[-1]["next"]

        for camera in args.cameras:
            scene_dir = TARGET_ROOT / scene_name / camera
            scene_dir.mkdir(parents=True, exist_ok=True)
            n = 0
            for idx, sample in enumerate(samples):
                if camera not in sample["data"]:
                    continue
                cam_data = nusc.get("sample_data", sample["data"][camera])
                src = (dataroot / cam_data["filename"]).resolve()
                dst = scene_dir / f"frame_{idx:04d}.jpg"
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                if not src.exists():
                    print(f"    WARNING: source missing for {scene_name}/{camera} idx{idx}: {src}")
                    continue
                if args.copy:
                    shutil.copy2(src, dst)
                else:
                    dst.symlink_to(src)
                n += 1
                total_links += 1
            print(f"  {scene_name}/{camera}: {n} frames -> {scene_dir}")

    print(f"\nMaterialized {total_links} frames ({'copied' if args.copy else 'symlinked'}).")

    # Coverage check against dataset.json
    if DATASET_PATH.exists():
        with open(DATASET_PATH) as f:
            dataset = json.load(f)
        missing = []
        for entry in dataset["entries"]:
            for path in entry["image_paths"]:
                if not Path(path).exists():
                    missing.append((entry["id"], path))
        entries_ok = len(dataset["entries"]) - len({e for e, _ in missing})
        print(f"\nCoverage: {entries_ok}/{len(dataset['entries'])} entries have all images present")
        if missing:
            print(f"Missing images ({len(missing)}):")
            for eid, p in missing[:15]:
                print(f"  [{eid}] {p}")
            if len(missing) > 15:
                print(f"  ... and {len(missing) - 15} more")

    print("\nSetup complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
