#!/usr/bin/env python3
"""
Assemble the final grounded data/dataset.json from:
  - data/grounding/item_specs.json   (GT-derived questions / options / gold / POPE)
  - a verification-workflow output    (visible_elements, traffic-light state, QC)

Gold answers for the objective subcategories stay GT-derived; for
traffic_light_transition (no 3D GT) the gold is taken from the verifier's
reading of the actual light. visual_elements come from the verifier (what is
truly visible) so the faithfulness metric is meaningful.

Usage:
    python scripts/assemble_dataset.py --verdicts /path/to/workflow.output
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SPECS = Path("data/grounding/item_specs.json")
OUT = Path("data/dataset.json")


def load_verdicts(path):
    raw = Path(path).read_text()
    data = json.loads(raw)
    arr = None
    if isinstance(data, list):
        arr = data
    elif isinstance(data, dict):
        # find the first value that is a list of verdict dicts
        for v in data.values():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "id" in v[0]:
                arr = v
                break
    if arr is None:
        raise ValueError("could not locate verdict array in output file")
    return {v["id"]: v for v in arr if isinstance(v, dict) and "id" in v}


def traffic_gold_from_state(state, options):
    """Map a read light-state to the matching option letter."""
    s = (state or "").lower().replace(" ", "").replace("_", "").replace("-", "")
    # s examples: "redgreen" / "red>green", "greenred", "staysred", "staysgreen", "noclearlight"
    key = None
    if "noclear" in s or "nolight" in s or s in ("na", "n/a", ""):
        return None
    if "stays" in s or "throughout" in s or "constant" in s:
        if "red" in s:
            key = "stays_red"
        elif "green" in s:
            key = "stays_green"
    elif "red" in s and "green" in s:
        # order of appearance decides direction
        key = "red->green" if s.find("red") < s.find("green") else "green->red"
    elif "green" in s and ("amber" in s or "yellow" in s or "stop" in s):
        key = "green->red"
    if key is None:
        return None
    needles = {"red->green": "red → green", "green->red": "green → red",
               "stays_red": "stays red", "stays_green": "stays green"}[key]
    for letter, text in options.items():
        if needles in text.lower():
            return letter
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True, help="workflow .output file with verdict JSON array")
    args = ap.parse_args()

    specs = json.load(open(SPECS))
    verdicts = load_verdicts(args.verdicts)
    print(f"Loaded {len(specs)} specs, {len(verdicts)} verdicts")

    entries = []
    flags = []
    agree = disagree = unsure = 0
    tl_set = tl_flag = 0

    for sp in specs:
        eid = sp["id"]
        v = verdicts.get(eid, {})
        ve = v.get("visible_elements") or []
        gold = sp["gold_answer"]
        provenance = "nuscenes_gt"

        if sp["subcategory"] == "traffic_light_transition":
            state = v.get("traffic_light_state", "")
            tl_gold = traffic_gold_from_state(state, sp["options"])
            if tl_gold:
                gold = tl_gold
                provenance = "visual_traffic_light"
                tl_set += 1
            else:
                provenance = "ego_motion_proxy"
                tl_flag += 1
                flags.append((eid, "traffic_light", f"no clear light read (state={state!r}); using ego-motion proxy gold {gold}"))
        else:
            # QC: compare verifier's read against GT gold (advisory only)
            rg = v.get("recommended_gold", "unsure")
            if rg == "unsure" or v.get("answerable") is False:
                unsure += 1
            elif rg == gold:
                agree += 1
            else:
                disagree += 1
                flags.append((eid, sp["subcategory"],
                              f"verifier read {rg} vs GT gold {gold}; issue={v.get('issue','')[:90]}"))
            if v.get("answerable") is False:
                flags.append((eid, sp["subcategory"], f"verifier: NOT answerable -- {v.get('issue','')[:90]}"))

        entries.append({
            "id": eid,
            "category": sp["category"],
            "subcategory": sp["subcategory"],
            "question": sp["question"],
            "options": sp["options"],
            "gold_answer": gold,
            "rationale": sp["rationale"],
            "scene_type": sp["scene_type"],
            "difficulty": sp["difficulty"],
            "input_type": sp["input_type"],
            "nuscenes_scene_name": sp["nuscenes_scene_name"],
            "image_paths": sp["image_paths"],
            "visual_elements": ve,
            "pope_probes": sp["pope_probes"],
            "gold_provenance": provenance,
        })

    meta = {
        "name": "AD-VQA60",
        "description": "60 grounded driving QA items over nuScenes; gold answers derived from "
                       "nuScenes 3D ground-truth annotations (positions/ranges/visibility/ego CAN-bus "
                       "motion), traffic-light state read from frames; balanced across spatial/temporal/3D.",
        "num_entries": len(entries),
        "by_category": dict(Counter(e["category"] for e in entries)),
        "by_subcategory": dict(Counter(e["subcategory"] for e in entries)),
        "by_scene_type": dict(Counter(e["scene_type"] for e in entries)),
        "by_difficulty": dict(Counter(e["difficulty"] for e in entries)),
        "by_input_type": dict(Counter(e["input_type"] for e in entries)),
        "gold_distribution": dict(Counter(e["gold_answer"] for e in entries)),
        "source": "nuScenes v1.0-trainval (10 scenes)",
    }

    OUT.write_text(json.dumps({"metadata": meta, "entries": entries}, indent=2))
    print(f"\nWrote {OUT} with {len(entries)} entries")
    print("traffic-light gold from frames:", tl_set, "| proxy fallback:", tl_flag)
    print(f"verifier QC (objective items): agree={agree} disagree={disagree} unsure/unanswerable={unsure}")
    pope_yes = sum(1 for e in entries for p in e["pope_probes"] if p["answer"] == "yes")
    pope_no = sum(1 for e in entries for p in e["pope_probes"] if p["answer"] == "no")
    print(f"POPE probes: {pope_yes} yes / {pope_no} no")
    print(f"\n{len(flags)} items flagged for review:")
    for eid, sub, msg in sorted(flags):
        print(f"  [{eid}] {sub}: {msg}")


if __name__ == "__main__":
    main()
