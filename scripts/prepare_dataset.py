#!/usr/bin/env python3
"""
Regenerate or verify dataset.json entries against actual nuScenes mini images.

Usage:
    python scripts/prepare_dataset.py --mode verify
    python scripts/prepare_dataset.py --mode update-paths
    python scripts/prepare_dataset.py --mode generate --scene scene-0061

Modes:
    verify        Check that all image_paths in dataset.json exist on disk.
    update-paths  Re-scan data/images/nuscenes/ and fix any broken paths.
    generate      Print available frames for a given scene (for manual annotation).

Run setup_nuscenes.py first to populate data/images/nuscenes/.
"""
import argparse
import json
from pathlib import Path


DATASET_PATH = Path("data/dataset.json")
IMAGES_ROOT = Path("data/images/nuscenes")


def verify(dataset: dict) -> int:
    missing = []
    for entry in dataset["entries"]:
        for path in entry["image_paths"]:
            if not Path(path).exists():
                missing.append((entry["id"], path))

    total_images = sum(len(e["image_paths"]) for e in dataset["entries"])
    present = total_images - len(missing)
    print(f"Images present: {present}/{total_images}")

    if not missing:
        print("All images found.")
    else:
        print(f"\nMissing ({len(missing)}):")
        for eid, p in missing:
            print(f"  [{eid}] {p}")
    return len(missing)


def update_paths(dataset: dict) -> dict:
    """Remap image_paths to match available frames in data/images/nuscenes/."""
    updated = 0
    for entry in dataset["entries"]:
        scene = entry.get("nuscenes_scene_name", "")
        scene_dir = IMAGES_ROOT / scene / "CAM_FRONT"
        if not scene_dir.exists():
            continue

        available = sorted(scene_dir.glob("frame_*.jpg"))
        new_paths = []
        for old_path in entry["image_paths"]:
            # Extract frame index from old path
            stem = Path(old_path).stem  # e.g. frame_0000
            candidate = scene_dir / f"{stem}.jpg"
            if candidate.exists():
                new_paths.append(str(candidate))
            elif available:
                # Clamp to available range
                idx_str = stem.split("_")[-1] if "_" in stem else "0"
                try:
                    idx = min(int(idx_str), len(available) - 1)
                    new_paths.append(str(available[idx]))
                except ValueError:
                    new_paths.append(str(available[0]))

        if new_paths and new_paths != entry["image_paths"]:
            entry["image_paths"] = new_paths
            updated += 1

    print(f"Updated paths for {updated} entries.")
    return dataset


def generate(scene_name: str):
    """List available frames for a scene to assist with manual annotation."""
    scene_dir = IMAGES_ROOT / scene_name / "CAM_FRONT"
    if not scene_dir.exists():
        print(f"Scene directory not found: {scene_dir}")
        print("Run scripts/setup_nuscenes.py first.")
        return

    frames = sorted(scene_dir.glob("frame_*.jpg"))
    print(f"Scene: {scene_name}  ({len(frames)} CAM_FRONT frames)")
    for i, f in enumerate(frames):
        print(f"  [{i:4d}] {f.name}  →  {f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["verify", "update-paths", "generate"], default="verify")
    parser.add_argument("--scene", default="scene-0061", help="Scene name for 'generate' mode")
    args = parser.parse_args()

    if not DATASET_PATH.exists():
        print(f"ERROR: {DATASET_PATH} not found. Expected dataset file.")
        return 1

    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    if args.mode == "verify":
        missing = verify(dataset)
        return 1 if missing else 0

    elif args.mode == "update-paths":
        dataset = update_paths(dataset)
        with open(DATASET_PATH, "w") as f:
            json.dump(dataset, f, indent=2)
        print(f"Saved updated {DATASET_PATH}")
        verify(dataset)

    elif args.mode == "generate":
        generate(args.scene)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
