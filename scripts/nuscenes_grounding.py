#!/usr/bin/env python3
"""
Extract nuScenes 3D ground-truth annotations for the keyframes referenced by
data/dataset.json, so we can ground / validate the QA gold answers.

For every (scene, frame_idx) referenced by the dataset (and a small neighborhood
around it), we record, in the EGO frame at that keyframe:
    - the full object inventory (category + counts)
    - per-object: forward distance (x, +ahead), lateral offset (y, +left),
      euclidean range, whether the box is visible in CAM_FRONT, and the
      nuScenes visibility level (0..4 -> fraction visible across cameras)
    - ego speed (m/s) and yaw rate (rad/s), estimated from neighboring ego poses

Output: data/grounding/scene_annotations.json
    { "scene-0061": { "0": { "ego": {...}, "objects": [...], "counts": {...},
                             "cam_front_counts": {...} }, "2": {...}, ... }, ... }

Run inside the project env:
    python scripts/nuscenes_grounding.py
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_DATAROOT = os.environ.get("NUSCENES_DATAROOT", "/p0/data_ssd/matthew/nuscenes")
DEFAULT_VERSION = os.environ.get("NUSCENES_VERSION", "v1.0-trainval")
DATASET_PATH = Path("data/dataset.json")
OUT_PATH = Path("data/grounding/scene_annotations.json")
CAMERA = "CAM_FRONT"


def quaternion_to_yaw(q):
    # q = [w, x, y, z]; yaw about z
    w, x, y, z = q
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def short_cat(name: str) -> str:
    """Map nuScenes category to a coarse label."""
    n = name.lower()
    if "human" in n or "pedestrian" in n:
        return "pedestrian"
    if "bicycle" in n:
        return "bicycle"
    if "motorcycle" in n:
        return "motorcycle"
    if "bus" in n:
        return "bus"
    if "truck" in n:
        return "truck"
    if "trailer" in n:
        return "trailer"
    if "construction" in n and "vehicle" in n:
        return "construction_vehicle"
    if "emergency" in n:
        return "emergency_vehicle"
    if "car" in n:
        return "car"
    if "trafficcone" in n or "traffic_cone" in n or "cone" in n:
        return "traffic_cone"
    if "barrier" in n:
        return "barrier"
    if "pushable" in n or "debris" in n:
        return "debris"
    if "animal" in n:
        return "animal"
    return n.split(".")[-1] if "." in n else n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", default=DEFAULT_DATAROOT)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--neighborhood", type=int, default=0,
                        help="Also dump +/- N keyframes around each referenced frame")
    parser.add_argument("--all-frames", action="store_true",
                        help="Dump every keyframe of each referenced scene (ignores neighborhood)")
    parser.add_argument("--out", default=str(OUT_PATH), help="Output JSON path")
    args = parser.parse_args()
    out_path = Path(args.out)

    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion

    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    # Collect referenced (scene, frame_idx)
    import re
    ref = {}
    fr_re = re.compile(r"nuscenes/([^/]+)/[^/]+/frame_(\d+)\.jpg")
    for e in dataset["entries"]:
        for p in e["image_paths"]:
            m = fr_re.search(p)
            if m:
                ref.setdefault(m.group(1), set()).add(int(m.group(2)))

    print(f"Loading nuScenes {args.version} ...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    scene_by_name = {s["name"]: s for s in nusc.scene}

    out = {}
    scene_meta = {}
    for scene_name in ref:
        sc = scene_by_name.get(scene_name)
        if sc is None:
            continue
        desc = sc.get("description", "")
        log = nusc.get("log", sc["log_token"])
        location = log.get("location", "")
        d = desc.lower()
        scene_meta[scene_name] = {
            "description": desc,
            "location": location,
            "n_keyframes": sc["nbr_samples"],
            "is_night": "night" in d,
            "is_rain": "rain" in d,
        }
    out["_scene_meta"] = scene_meta

    for scene_name, frames in sorted(ref.items()):
        scene = scene_by_name.get(scene_name)
        if scene is None:
            print(f"  WARNING: {scene_name} not found")
            continue

        # All samples in order
        samples = []
        tok = scene["first_sample_token"]
        while tok:
            s = nusc.get("sample", tok)
            samples.append(s)
            tok = s["next"]

        # ego translations + yaw + time for speed estimate (use CAM_FRONT ego_pose)
        ego_xyz, ego_yaw, ego_t = [], [], []
        for s in samples:
            sd = nusc.get("sample_data", s["data"][CAMERA])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            ego_xyz.append(np.array(ep["translation"]))
            ego_yaw.append(quaternion_to_yaw(ep["rotation"]))
            ego_t.append(sd["timestamp"] / 1e6)

        if args.all_frames:
            want = list(range(len(samples)))
        else:
            want = set(frames)
            for d in range(1, args.neighborhood + 1):
                for fidx in list(frames):
                    want.add(fidx - d); want.add(fidx + d)
            want = sorted(i for i in want if 0 <= i < len(samples))

        scene_out = {}
        for idx in want:
            sample = samples[idx]
            cam_token = sample["data"][CAMERA]
            # boxes in CAM_FRONT camera frame + visibility in image
            data_path, boxes_cam, K = nusc.get_sample_data(cam_token)
            from nuscenes.utils.geometry_utils import box_in_image, BoxVisibility, view_points
            imsize = (1600, 900)
            visible_in_cam = set()
            box2d = {}  # ann_token -> [x1,y1,x2,y2] in image pixels
            for b in boxes_cam:
                if box_in_image(b, K, imsize, vis_level=BoxVisibility.ANY):
                    visible_in_cam.add(b.token)
                    pts = view_points(b.corners(), K, normalize=True)[:2, :]
                    x1, y1 = pts.min(axis=1); x2, y2 = pts.max(axis=1)
                    box2d[b.token] = [round(float(x1)), round(float(y1)),
                                      round(float(x2)), round(float(y2))]

            # ego pose at this keyframe
            sd = nusc.get("sample_data", cam_token)
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            ego_trans = np.array(ep["translation"])
            ego_q = Quaternion(ep["rotation"])
            ego_rot_inv = ego_q.inverse

            objects = []
            counts = Counter()
            cam_counts = Counter()
            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                cat = short_cat(ann["category_name"])
                counts[cat] += 1
                # global -> ego frame
                gp = np.array(ann["translation"]) - ego_trans
                ep_local = ego_rot_inv.rotate(gp)  # x fwd, y left, z up (ego frame)
                fwd = float(ep_local[0]); left = float(ep_local[1])
                rng = float(np.hypot(fwd, left))
                vis = nusc.get("visibility", ann["visibility_token"])["level"] if ann.get("visibility_token") else None
                attrs = [nusc.get("attribute", t)["name"] for t in ann.get("attribute_tokens", [])]
                in_cam = ann_token in visible_in_cam
                if in_cam:
                    cam_counts[cat] += 1
                objects.append({
                    "category": cat,
                    "raw_category": ann["category_name"],
                    "instance": ann["instance_token"][:8],
                    "attribute": attrs[0] if attrs else None,
                    "forward_m": round(fwd, 1),
                    "left_m": round(left, 1),
                    "range_m": round(rng, 1),
                    "in_cam_front": in_cam,
                    "box_2d": box2d.get(ann_token),
                    "visibility": vis,
                    "num_lidar_pts": ann.get("num_lidar_pts"),
                })
            # sort by range
            objects.sort(key=lambda o: o["range_m"])

            # ego speed / yaw rate via finite difference
            speed = yaw_rate = None
            if 0 < idx < len(samples) - 1:
                dt = ego_t[idx + 1] - ego_t[idx - 1]
                if dt > 0:
                    disp = ego_xyz[idx + 1] - ego_xyz[idx - 1]
                    speed = round(float(np.linalg.norm(disp[:2]) / dt), 2)
                    dyaw = ego_yaw[idx + 1] - ego_yaw[idx - 1]
                    dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
                    yaw_rate = round(float(dyaw / dt), 3)
            elif idx == 0 and len(samples) > 1:
                dt = ego_t[1] - ego_t[0]
                if dt > 0:
                    speed = round(float(np.linalg.norm((ego_xyz[1] - ego_xyz[0])[:2]) / dt), 2)

            scene_out[str(idx)] = {
                "ego": {"speed_mps": speed, "yaw_rate_rps": yaw_rate},
                "counts": dict(counts),
                "cam_front_counts": dict(cam_counts),
                "objects": objects,
            }
        out[scene_name] = scene_out
        print(f"  {scene_name}: {len(scene_out)} frames, "
              f"{sum(len(v['objects']) for v in scene_out.values())} annotations")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
