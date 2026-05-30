#!/usr/bin/env python3
"""
Validate the assembled data/dataset.json:
  - balance (category / subcategory / scene_type / difficulty / input_type / gold)
  - all referenced images exist
  - POPE probes are consistent with nuScenes 3D ground truth (the failure that
    made the original draft invalid): a 'no' probe must reference a category truly
    absent from the scene; a 'yes' probe a category truly present in CAM_FRONT.

Usage: python scripts/validate_dataset.py
"""
import json
import re
from collections import Counter
from pathlib import Path

DATA = Path("data/dataset.json")
GROUND = Path("data/grounding/scene_annotations_all.json")
fr_re = re.compile(r"nuscenes/([^/]+)/[^/]+/frame_(\d+)\.jpg")

KW = {"bus": "bus", "cyclist": "bicycle", "bicycle": "bicycle", "cone": "traffic_cone",
      "truck": "truck", "pedestrian": "pedestrian", "motorcycle": "motorcycle",
      "barrier": "barrier", "construction vehicle": "construction_vehicle",
      "trailer": "trailer", "animal": "animal"}


def cat_for(q):
    ql = q.lower()
    for kw, c in KW.items():
        if kw in ql:
            return c
    return None


def main():
    ds = json.load(open(DATA))
    entries = ds["entries"]
    g = json.load(open(GROUND))
    print(f"=== AD-VQA60 validation ({len(entries)} entries) ===")
    for f in ["category", "subcategory", "scene_type", "difficulty", "input_type"]:
        print(f"  {f}: {dict(Counter(e[f] for e in entries))}")
    print(f"  gold: {dict(Counter(e['gold_answer'] for e in entries))}")
    print(f"  provenance: {dict(Counter(e.get('gold_provenance') for e in entries))}")

    # images
    missing = [p for e in entries for p in e["image_paths"] if not Path(p).exists()]
    print(f"\nimages: {sum(len(e['image_paths']) for e in entries)} referenced, {len(missing)} missing")

    # visual_elements coverage
    empty_ve = [e["id"] for e in entries if not e.get("visual_elements")]
    print(f"visual_elements: {len(entries)-len(empty_ve)}/{len(entries)} populated"
          + (f"; empty: {empty_ve}" if empty_ve else ""))

    # POPE consistency vs GT
    bad = []
    checkable = 0
    for e in entries:
        frames = [(m.group(1), str(int(m.group(2)))) for p in e["image_paths"] if (m := fr_re.search(p))]
        present_any, present_cam = set(), set()
        for sc, fi in frames:
            fd = g.get(sc, {}).get(fi)
            if fd:
                present_any |= set(fd["counts"])
                present_cam |= set(fd["cam_front_counts"])
        for pr in e["pope_probes"]:
            c = cat_for(pr["question"])
            if c is None:
                continue
            checkable += 1
            ans = pr["answer"].lower()
            if ans == "no" and c in present_any:
                bad.append((e["id"], "says NO but present", pr["question"], c))
            elif ans == "yes" and c not in present_cam:
                bad.append((e["id"], "says YES but not visible", pr["question"], c))
    npope = sum(len(e["pope_probes"]) for e in entries)
    print(f"\nPOPE: {npope} probes ({checkable} GT-checkable); contradictions vs GT: {len(bad)}")
    for eid, kind, q, c in bad[:20]:
        print(f"  [{eid}] {kind}: '{q}' (cat={c})")
    print("\nVALID" if not missing and not bad and not empty_ve else "\nISSUES ABOVE")


if __name__ == "__main__":
    main()
