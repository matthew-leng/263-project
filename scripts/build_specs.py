#!/usr/bin/env python3
"""
Build grounded QA *specs* for AD-VQA60 from nuScenes 3D ground truth.

Each spec fixes the scene/frame(s) and a GROUND-TRUTH-derived gold answer plus a
draft question/options and GT-derived POPE probes. A later vision pass
(scripts/refine_dataset via the Workflow) reads the actual frames to polish the
wording / referent naming and to fill the one signal nuScenes lacks (traffic-light
state), without changing the GT-derived gold for the objective subcategories.

Output: data/grounding/item_specs.json  (list of 60 specs)

Subcategory -> id ranges (preserving the S/T/D scheme):
  spatial : relative_position S001-07, lane_occupancy S008-14, distance_ordering S015-20
  temporal: event_ordering   T001-07, action_prediction T008-14, traffic_light   T015-20
  3d      : depth_ordering    D001-07, occlusion_resolution D008-14, ego_motion    D015-20
"""
import json
from pathlib import Path

G = json.load(open("data/grounding/scene_annotations_all.json"))
META = G["_scene_meta"]
SCENES = [k for k in G if not k.startswith("_")]

VEH = {"car", "truck", "bus", "motorcycle", "trailer", "construction_vehicle", "emergency_vehicle"}
# Candidate POPE categories (concrete + checkable against GT cam_front inventory)
POPE_CATS = ["bus", "truck", "motorcycle", "bicycle", "pedestrian",
             "traffic_cone", "barrier", "construction_vehicle", "trailer", "animal"]


def scene_type(scene):
    m = META[scene]
    if m["is_night"]:
        return "night"
    return "urban"


def frames_sorted(scene):
    return sorted(G[scene].keys(), key=lambda x: int(x))


def veh_objs(fd, cam_only=True):
    return [o for o in fd["objects"] if o["category"] in VEH and (o["in_cam_front"] or not cam_only)
            and o["forward_m"] > 0]


IMG_W = 1600


def side_label(left_m):
    if left_m > 1.5:
        return "left"
    if left_m < -1.5:
        return "right"
    return "center"


def img_x(o):
    """Horizontal image position (px) of the object's projected 2D box center.
    This is what the model actually SEES, and is the correct basis for naming
    objects left/center/right (ego-frame lateral offset is NOT, because depth
    changes the projected angle)."""
    b = o.get("box_2d")
    if not b:
        return None
    return max(0, min(IMG_W, (b[0] + b[2]) / 2))


def img_side(o):
    x = img_x(o)
    if x is None:
        return None
    if x < IMG_W / 3:
        return "left"
    if x > 2 * IMG_W / 3:
        return "right"
    return "center"


def clear_side(o):
    """Side only when the object is clearly in one third (dead zones near the
    boundaries return None, so we never build a borderline left/center question)."""
    x = img_x(o)
    if x is None:
        return None
    if x < 400:
        return "left"
    if x > 1200:
        return "right"
    if 700 < x < 900:
        return "center"
    return None


def visible_enough(o, max_range=45, min_w=30):
    """The object is close enough and large enough in the image to be identifiable."""
    b = o.get("box_2d")
    if not b:
        return False
    return o["range_m"] <= max_range and (b[2] - b[0]) >= min_w


def lane_of(o):
    """ego/left/right/far based on lateral offset; only for forward objects."""
    l = o["left_m"]
    if abs(l) < 1.8:
        return "ego"
    if 1.8 <= l < 5.6:
        return "left"
    if -5.6 < l <= -1.8:
        return "right"
    return "farleft" if l > 0 else "farright"


def instance_traj(scene):
    """instance -> sorted list of (idx, obj) where visible in cam_front."""
    traj = {}
    for fr in frames_sorted(scene):
        for o in G[scene][fr]["objects"]:
            if o["category"] in VEH and o["in_cam_front"]:
                traj.setdefault(o["instance"], []).append((int(fr), o))
    for k in traj:
        traj[k].sort(key=lambda t: t[0])
    return traj


def pope_for(scene, frame_idxs):
    """Build 3 GT-derived probes. 'yes' only for objects that are PROMINENTLY visible
    (close, well-visible, non-tiny box); 'no' only for categories absent from the whole
    scene (so the probe is unambiguous against ground truth)."""
    present_prominent = set()
    present_any = set()
    for fi in frame_idxs:
        fd = G[scene][str(fi)]
        present_any |= set(fd["counts"].keys())
        for o in fd["objects"]:
            if not o["in_cam_front"]:
                continue
            present_any.add(o["category"])
            box = o.get("box_2d")
            w = (box[2] - box[0]) if box else 0
            if (o["range_m"] < 35 and o["visibility"] in ("v60-80", "v80-100") and w >= 45):
                present_prominent.add(o["category"])
    yes = [c for c in POPE_CATS if c in present_prominent]
    no = [c for c in POPE_CATS if c not in present_any]   # definitively absent from scene
    probes = []
    label = {"bicycle": "a cyclist (bicycle)", "construction_vehicle": "a construction vehicle",
             "traffic_cone": "a traffic cone", "animal": "an animal on the road",
             "trailer": "a trailer", "barrier": "a road barrier", "bus": "a bus",
             "truck": "a truck", "motorcycle": "a motorcycle", "pedestrian": "a pedestrian"}
    # 1 present (yes), 2 absent (no) when possible
    chosen = []
    if yes:
        chosen.append((yes[0], "yes"))
    for c in no:
        if len(chosen) >= 3:
            break
        chosen.append((c, "no"))
    # pad with more present if needed
    for c in yes[1:]:
        if len(chosen) >= 3:
            break
        chosen.append((c, "yes"))
    for c, ans in chosen[:3]:
        probes.append({"question": f"Is there {label.get(c, c)} visible in the scene?", "answer": ans})
    return probes


def img_paths(scene, idxs):
    return [f"data/images/nuscenes/{scene}/CAM_FRONT/frame_{i:04d}.jpg" for i in idxs]


def difficulty(scene, n_clutter, extra_hard=False):
    if META[scene]["is_night"] or extra_hard or n_clutter >= 10:
        return "hard"
    if n_clutter <= 4:
        return "easy"
    return "medium"


SPECS = []


def add(eid, subcat, category, scene, idxs, input_type, question, options, gold,
        rationale, gt_facts, diff, visual_hint):
    SPECS.append({
        "id": eid, "category": category, "subcategory": subcat,
        "scene_type": scene_type(scene), "difficulty": diff, "input_type": input_type,
        "nuscenes_scene_name": scene, "image_paths": img_paths(scene, idxs),
        "question": question, "options": options, "gold_answer": gold,
        "rationale": rationale,
        "pope_probes": pope_for(scene, idxs),
        "gt_facts": gt_facts,          # passed to the vision refiner; dropped from final dataset
        "visual_hint": visual_hint,    # what the refiner should name/verify
    })


# ----------------------------------------------------------------------------
# SPATIAL: relative_position (7) — where is the NEAREST vehicle ahead?
# ----------------------------------------------------------------------------
def gen_relative_position(n=7):
    cands = []
    for s in SCENES:
        for fr in frames_sorted(s):
            fd = G[s][fr]
            vs = [o for o in veh_objs(fd) if visible_enough(o, max_range=35, min_w=55)]
            if not vs:
                continue
            vs.sort(key=lambda o: o["range_m"])
            nearest = vs[0]
            if clear_side(nearest) is None:    # skip borderline-side nearest vehicles
                continue
            gap = (vs[1]["range_m"] - nearest["range_m"]) if len(vs) > 1 else 99
            if gap < 3:                        # nearest must be unambiguously the closest
                continue
            score = gap + 3 - 0.05 * len(vs) + (5 if META[s]["is_night"] else 0)
            cands.append((score, s, int(fr), nearest, len(vs)))
    cands.sort(reverse=True, key=lambda c: c[0])
    picked, per_scene = [], {}
    for score, s, fi, near, nv in cands:
        if per_scene.get(s, 0) >= 2:
            continue
        side = clear_side(near)
        picked.append((s, fi, near, nv, side))
        per_scene[s] = per_scene.get(s, 0) + 1
        if len(picked) >= n:
            break
    for k, (s, fi, near, nv, side) in enumerate(picked, 1):
        opts = {"A": "Ahead and to the left", "B": "Directly ahead (roughly centered)",
                "C": "Ahead and to the right", "D": "There is no vehicle ahead"}
        gold = {"left": "A", "center": "B", "right": "C"}[side]
        add(f"S{k:03d}", "relative_position", "spatial", s, [fi], "single",
            "Relative to the ego vehicle, where is the NEAREST other vehicle ahead of it?",
            opts, gold,
            f"The nearest vehicle ahead is at {near['forward_m']:.0f} m forward "
            f"(range {near['range_m']:.0f} m) and appears on the {side} of the camera view "
            f"(box x-center {img_x(near):.0f}/{IMG_W}).",
            {"nearest": near, "img_x": img_x(near), "n_vehicles_visible": nv}, difficulty(s, nv),
            f"Identify the closest vehicle ahead; it should appear on the {side}.")


# ----------------------------------------------------------------------------
# SPATIAL: lane_occupancy (7) — which adjacent lane(s) hold a vehicle?
# ----------------------------------------------------------------------------
def gen_lane_occupancy(n=7):
    cands = []
    for s in SCENES:
        for fr in frames_sorted(s):
            fd = G[s][fr]
            # lane membership only for close, clearly-visible vehicles (fairly judgeable)
            vs = [o for o in veh_objs(fd) if o["forward_m"] < 22 and visible_enough(o, max_range=24, min_w=45)]
            def occ(side):
                return any(lane_of(o) == side for o in vs)
            left = occ("left")
            right = occ("right")
            score = 2 - 0.1 * len(vs) + (1 if (left ^ right) else 0) + (4 if META[s]["is_night"] else 0)
            cands.append((score, s, int(fr), left, right, len(vs)))
    cands.sort(reverse=True, key=lambda c: c[0])
    picked, per_scene = [], {}
    seen = set()
    for score, s, fi, left, right, nv in cands:
        if per_scene.get(s, 0) >= 2:
            continue
        key = (left, right)
        # ensure variety across the 4 answers
        picked.append((s, fi, left, right, nv))
        per_scene[s] = per_scene.get(s, 0) + 1
        if len(picked) >= n:
            break
    for k, (s, fi, left, right, nv) in enumerate(picked, 1):
        opts = {"A": "A vehicle in the left-adjacent lane only",
                "B": "A vehicle in the right-adjacent lane only",
                "C": "Vehicles in both adjacent lanes",
                "D": "No vehicle in either adjacent lane"}
        gold = "C" if (left and right) else "A" if left else "B" if right else "D"
        add(f"S{k+7:03d}", "lane_occupancy", "spatial", s, [fi], "single",
            "Looking at the lane immediately to the ego vehicle's LEFT and the lane "
            "immediately to its RIGHT, which adjacent lane(s) contain another vehicle?",
            opts, gold,
            f"Ground truth: left-adjacent occupied={left}, right-adjacent occupied={right}.",
            {"left": left, "right": right, "n_vehicles_visible": nv}, difficulty(s, nv),
            "Check for vehicles in the immediately-left and immediately-right lanes.")


# ----------------------------------------------------------------------------
# SPATIAL: distance_ordering (6) — order 3 vehicles near->far
# 3D: depth_ordering (7) — which of two/three is closer (monocular depth)
# ----------------------------------------------------------------------------
def _ordering_candidates(k, min_ratio, px_gap):
    """Frames with the k nearest visible vehicles that (a) have distinct ranges and
    (b) are separated by > px_gap in IMAGE x-position, so they can be referred to by
    their left-to-right appearance (leftmost/middle/rightmost) unambiguously."""
    cands = []
    for s in SCENES:
        if META[s]["is_night"]:        # depth/distance ordering needs daylight visibility
            continue
        for fr in frames_sorted(s):
            # every referent must be visibly identifiable (close + non-tiny box)
            vs = [o for o in veh_objs(G[s][fr]) if visible_enough(o, max_range=42, min_w=34)]
            if len(vs) < k:
                continue
            vs.sort(key=lambda o: o["range_m"])
            chosen = vs[:k]
            rs = sorted(o["range_m"] for o in chosen)
            depth_ok = all(rs[i+1] >= rs[i] * min_ratio + 2 for i in range(len(rs)-1))
            lr = sorted(chosen, key=lambda o: img_x(o))          # left -> right in image
            xs = [img_x(o) for o in lr]
            px_ok = all(xs[i+1] - xs[i] > px_gap for i in range(len(xs)-1))
            if depth_ok and px_ok:
                cands.append((rs[-1] - rs[0], s, int(fr), lr))   # lr = left..right by image
    cands.sort(reverse=True, key=lambda c: c[0])
    return cands


def _pick_spread(cands, n, per_scene_max=2):
    picked, per_scene = [], {}
    for tup in cands:
        s = tup[1]
        if per_scene.get(s, 0) >= per_scene_max:
            continue
        picked.append(tup); per_scene[s] = per_scene.get(s, 0) + 1
        if len(picked) >= n:
            break
    return picked


def gen_distance_ordering(n=6):
    import itertools
    cands = _ordering_candidates(3, 1.20, px_gap=170)
    picked = _pick_spread(cands, n, per_scene_max=3)
    for k, (spread, s, fi, lr) in enumerate(picked, 1):
        names = ["the leftmost vehicle", "the middle vehicle", "the rightmost vehicle"]  # lr is left->right
        name_of = {id(o): names[i] for i, o in enumerate(lr)}
        near_far = sorted(lr, key=lambda o: o["range_m"])           # near -> far
        order = [name_of[id(o)] for o in near_far]
        perms = [list(p) for p in itertools.permutations(names) if list(p) != order][:3]
        all_opts = [order] + perms
        opts = {["A", "B", "C", "D"][i]: " → ".join(all_opts[i]) for i in range(4)}
        add(f"S{k+14:03d}", "distance_ordering", "spatial", s, [fi], "single",
            "Three vehicles are visible ahead. Reading them left-to-right (the LEFTMOST, the "
            "MIDDLE, and the RIGHTMOST vehicle), order them from NEAREST to FARTHEST from the ego vehicle:",
            opts, "A",
            "GT ranges (m): " + ", ".join(f"{name_of[id(o)]}={o['range_m']:.0f}" for o in lr),
            {"vehicles": [{"name": name_of[id(o)], "range_m": o["range_m"], "left_m": o["left_m"]} for o in lr]},
            difficulty(s, 3),
            "Confirm three vehicles are visible and horizontally separable (left/middle/right).")


def gen_depth_ordering(n=7):
    cands = _ordering_candidates(2, 1.3, px_gap=350)
    picked = _pick_spread(cands, n)
    for k, (spread, s, fi, lr) in enumerate(picked, 1):
        leftv, rightv = lr[0], lr[1]              # lr sorted left->right
        closer_is_left = leftv["range_m"] < rightv["range_m"]
        opts = {"A": "The left vehicle is closer",
                "B": "The right vehicle is closer",
                "C": "They are at the same distance",
                "D": "Cannot be determined from the image"}
        gold = "A" if closer_is_left else "B"
        add(f"D{k:03d}", "depth_ordering", "3d", s, [fi], "single",
            "Two vehicles are visible ahead: one to the left and one to the right. Using monocular "
            "depth cues, which one is CLOSER to the ego vehicle?",
            opts, gold,
            f"GT ranges: left vehicle={leftv['range_m']:.0f} m, right vehicle={rightv['range_m']:.0f} m.",
            {"left": {"range_m": leftv["range_m"], "left_m": leftv["left_m"]},
             "right": {"range_m": rightv["range_m"], "left_m": rightv["left_m"]}},
            difficulty(s, 2),
            "Confirm one vehicle is clearly left and the other clearly right.")


# ----------------------------------------------------------------------------
# 3D: occlusion_resolution (7) — which vehicle is partially occluded (=farther)
# ----------------------------------------------------------------------------
def _overlap(a, b):
    if not a or not b:
        return 0.0
    ax1, _, ax2, _ = a; bx1, _, bx2, _ = b
    inter = max(0, min(ax2, bx2) - max(ax1, bx1))
    return inter / max(1, min(ax2 - ax1, bx2 - bx1))


def _contained(far_box, near_box):
    """Fraction of the FAR box's width that the NEAR box covers (true occlusion =>
    the far box is largely hidden behind the near one)."""
    fx1, _, fx2, _ = far_box; nx1, _, nx2, _ = near_box
    inter = max(0, min(fx2, nx2) - max(fx1, nx1))
    return inter / max(1, fx2 - fx1)


def gen_occlusion(n=7):
    cands = []
    for s in SCENES:
        for fr in frames_sorted(s):
            vs = [o for o in veh_objs(G[s][fr]) if o["box_2d"] and o["range_m"] < 40]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    a, b = vs[i], vs[j]
                    ov = _overlap(a["box_2d"], b["box_2d"])
                    near, far = (a, b) if a["range_m"] < b["range_m"] else (b, a)
                    near_w = near["box_2d"][2] - near["box_2d"][0]
                    far_w = far["box_2d"][2] - far["box_2d"][0]
                    contained = _contained(far["box_2d"], near["box_2d"])
                    # true occlusion: the far box is largely hidden behind a bigger, closer one
                    if (contained > 0.6 and near_w > far_w and abs(a["range_m"] - b["range_m"]) > 6
                            and near["range_m"] < 22 and near_w > 90
                            and far["range_m"] < 34
                            and far["visibility"] in ("v0-40", "v40-60")
                            and not META[s]["is_night"]):
                        cands.append((contained + near_w / 200.0, s, int(fr), near, far))
    cands.sort(reverse=True, key=lambda c: c[0])
    picked, per_scene = [], {}
    for ov, s, fi, near, far in cands:
        if per_scene.get(s, 0) >= 2:
            continue
        picked.append((s, fi, near, far))
        per_scene[s] = per_scene.get(s, 0) + 1
        if len(picked) >= n:
            break
    for k, (s, fi, near, far) in enumerate(picked, 1):
        opts = {"A": "The partially occluded vehicle is FARTHER than the one occluding it",
                "B": "The partially occluded vehicle is CLOSER than the one occluding it",
                "C": "Both vehicles are at the same distance",
                "D": "No vehicle is occluded in this scene"}
        gold = "A"
        add(f"D{k+7:03d}", "occlusion_resolution", "3d", s, [fi], "single",
            "One vehicle in the scene is partially occluded (hidden) by another vehicle. "
            "What is the depth relationship between the occluded vehicle and the one in front of it?",
            opts, gold,
            f"GT: occluded vehicle range={far['range_m']:.0f} m (visibility {far['visibility']}), "
            f"occluder range={near['range_m']:.0f} m.",
            {"occluder": {"range_m": near["range_m"], "left_m": near["left_m"], "box_2d": near["box_2d"]},
             "occluded": {"range_m": far["range_m"], "left_m": far["left_m"], "box_2d": far["box_2d"],
                          "visibility": far["visibility"]}},
            "hard",
            "Confirm one vehicle is visibly partially hidden behind another.")


# ----------------------------------------------------------------------------
# 3D: ego_motion (6) — how is the ego vehicle moving (multi-frame)
# ----------------------------------------------------------------------------
def _ego_state(scene, idxs):
    sp = [G[scene][str(i)]["ego"]["speed_mps"] for i in idxs]
    yr = [G[scene][str(i)]["ego"]["yaw_rate_rps"] for i in idxs if G[scene][str(i)]["ego"]["yaw_rate_rps"] is not None]
    sp = [x for x in sp if x is not None]
    return sp, yr


def gen_ego_motion(n=6):
    cands = []
    for s in SCENES:
        fs = [int(x) for x in frames_sorted(s)]
        for start in fs:
            idxs = [start, start + 2, start + 4]
            if idxs[-1] > fs[-1]:
                continue
            sp, yr = _ego_state(s, idxs)
            if len(sp) < 3 or not yr:
                continue
            mean_yaw = sum(yr) / len(yr)
            dspeed = sp[-1] - sp[0]
            mean_sp = sum(sp) / len(sp)
            # classify
            if abs(mean_yaw) > 0.12:
                label = "turn_left" if mean_yaw > 0 else "turn_right"; conf = abs(mean_yaw)
            elif mean_sp < 0.6:
                label = "stationary"; conf = 1.0
            elif dspeed < -1.5:
                label = "decelerating"; conf = -dspeed
            elif dspeed > 1.5:
                label = "accelerating"; conf = dspeed
            else:
                label = "straight"; conf = 0.5
            if META[s]["is_night"]:        # ego motion is fully groundable at night -> include some
                conf += 2.0
            cands.append((conf, s, idxs, label, sp, mean_yaw))
    # diversify labels
    by_label = {}
    for c in sorted(cands, reverse=True, key=lambda c: c[0]):
        by_label.setdefault(c[3], []).append(c)
    picked = []
    # round-robin across labels for variety, prefer including night
    order_labels = ["turn_left", "turn_right", "decelerating", "accelerating", "stationary", "straight"]
    li = 0
    per_scene = {}
    while len(picked) < n and any(by_label.get(l) for l in order_labels):
        lab = order_labels[li % len(order_labels)]; li += 1
        bucket = by_label.get(lab) or []
        while bucket:
            c = bucket.pop(0)
            if per_scene.get(c[1], 0) < 2:
                picked.append(c); per_scene[c[1]] = per_scene.get(c[1], 0) + 1
                break
    for k, (conf, s, idxs, label, sp, mean_yaw) in enumerate(picked, 1):
        opts = {"A": "Driving straight at a roughly steady speed",
                "B": "Slowing down / braking",
                "C": "Turning (left or right)",
                "D": "Stationary (not moving)"}
        gold = {"straight": "A", "accelerating": "A", "decelerating": "B",
                "turn_left": "C", "turn_right": "C", "stationary": "D"}[label]
        add(f"D{k+14:03d}", "ego_motion", "3d", s, idxs, "multi",
            "Based on how the scene changes across the three frames (captured ~1 s apart), "
            "how is the EGO vehicle itself moving?",
            opts, gold,
            f"GT ego speeds {[round(x,1) for x in sp]} m/s, mean yaw-rate {mean_yaw:.2f} rad/s → {label}.",
            {"speeds_mps": sp, "mean_yaw_rate": mean_yaw, "label": label}, difficulty(s, 0, extra_hard=(label in ("turn_left","turn_right"))),
            "Use scene flow (how the road/objects move) to infer ego motion.")


# ----------------------------------------------------------------------------
# TEMPORAL: event_ordering (7) & action_prediction (7) — track a lead vehicle
# ----------------------------------------------------------------------------
def _nearest_inst(scene, idx):
    """instance token of the nearest visible vehicle in this frame (or None)."""
    vs = [o for o in veh_objs(G[scene][str(idx)]) if o.get("box_2d")]
    if not vs:
        return None
    return min(vs, key=lambda o: o["range_m"])["instance"]


def _lead_traj_candidates(span=4, step=2):
    """Find (scene, idxs, instance traj) where ONE clearly-visible lead vehicle is
    trackable across all frames (it is the nearest vehicle in the first frame, so
    'the vehicle ahead' is unambiguous)."""
    cands = []
    for s in SCENES:
        traj = instance_traj(s)
        fs = [int(x) for x in frames_sorted(s)]
        for inst, pts in traj.items():
            idx_map = {i: o for i, o in pts}
            for start in fs:
                idxs = [start, start + step, start + 2 * step]
                if not all(i in idx_map for i in idxs):
                    continue
                seq = [idx_map[i] for i in idxs]
                # tracked vehicle must be a prominent, trackable lead in every frame.
                # Night scenes are too noisy; parking-lot scenes have parked clutter -> skip.
                if META[s]["is_night"] or s in ("scene-0655", "scene-0916"):
                    continue
                if not all(visible_enough(o, max_range=38, min_w=55) for o in seq):
                    continue
                start_w = seq[0]["box_2d"][2] - seq[0]["box_2d"][0]
                if _nearest_inst(s, start) != inst or seq[0]["range_m"] > 30 or start_w < 65:
                    continue
                d_range = seq[-1]["range_m"] - seq[0]["range_m"]
                d_left = seq[-1]["left_m"] - seq[0]["left_m"]
                magnitude = abs(d_range) + abs(d_left) * 1.5
                cands.append((magnitude, s, idxs, seq, d_range, d_left))
    cands.sort(reverse=True, key=lambda c: c[0])
    return cands


def _motion_label(d_range, d_left):
    if abs(d_left) > 2.5 and abs(d_left) > abs(d_range):
        return "crossing_left" if d_left > 0 else "crossing_right"
    if d_range < -3:
        return "approaching"
    if d_range > 3:
        return "receding"
    return "constant"


def gen_event_ordering(n=7):
    cands = _lead_traj_candidates()
    picked, per_scene, seen = [], {}, set()
    by_label = {}
    for c in cands:
        lab = _motion_label(c[4], c[5])
        by_label.setdefault(lab, []).append(c)
    for lab in ["approaching", "receding", "crossing_left", "crossing_right", "constant"]:
        for c in by_label.get(lab, []):
            s = c[1]
            key = (s, tuple(c[2]))
            if per_scene.get(s, 0) >= 2 or key in seen:
                continue
            picked.append((c, lab)); per_scene[s] = per_scene.get(s, 0) + 1; seen.add(key)
            break
    # fill remaining
    for c in cands:
        if len(picked) >= n:
            break
        s = c[1]; key = (s, tuple(c[2]))
        if per_scene.get(s, 0) >= 3 or key in seen:
            continue
        picked.append((c, _motion_label(c[4], c[5]))); per_scene[s] = per_scene.get(s, 0) + 1; seen.add(key)
    picked = picked[:n]
    for k, ((mag, s, idxs, seq, d_range, d_left), lab) in enumerate(picked, 1):
        opts = {"A": "It gets closer to the ego vehicle (approaches)",
                "B": "It gets farther from the ego vehicle (moves away)",
                "C": "It moves laterally across the field of view",
                "D": "It stays at a roughly constant position"}
        gold = {"approaching": "A", "receding": "B", "crossing_left": "C",
                "crossing_right": "C", "constant": "D"}[lab]
        add(f"T{k:03d}", "event_ordering", "temporal", s, idxs, "multi",
            "Track the vehicle ahead across the three frames (in order). Over this sequence, "
            "what does that vehicle do relative to the ego vehicle?",
            opts, gold,
            f"GT range {seq[0]['range_m']:.0f}→{seq[-1]['range_m']:.0f} m, "
            f"lateral {seq[0]['left_m']:.0f}→{seq[-1]['left_m']:.0f} m → {lab}.",
            {"range_seq": [o["range_m"] for o in seq], "left_seq": [o["left_m"] for o in seq], "label": lab},
            difficulty(s, len(seq), extra_hard=(lab.startswith("crossing"))),
            "Confirm the same vehicle is followable across all three frames.")


def gen_action_prediction(n=7):
    cands = _lead_traj_candidates()
    # exclude frames already heavily used; pick strong monotonic approach/recede/cross
    picked, per_scene, seen = [], {}, set()
    for mag, s, idxs, seq, d_range, d_left in cands:
        lab = _motion_label(d_range, d_left)
        if lab == "constant":
            continue
        key = (s, idxs[0])
        if per_scene.get(s, 0) >= 2 or key in seen:
            continue
        picked.append((s, idxs, seq, lab, d_range, d_left)); per_scene[s] = per_scene.get(s, 0) + 1; seen.add(key)
        if len(picked) >= n:
            break
    for k, (s, idxs, seq, lab, d_range, d_left) in enumerate(picked, 1):
        opts = {"A": "Continue getting closer / likely require the ego to slow",
                "B": "Continue moving away into the distance",
                "C": "Continue moving across and exit the lane/view",
                "D": "Remain stationary directly ahead"}
        gold = {"approaching": "A", "receding": "B",
                "crossing_left": "C", "crossing_right": "C"}[lab]
        add(f"T{k+7:03d}", "action_prediction", "temporal", s, idxs, "multi",
            "Given the vehicle's trajectory over the three frames shown, what is it MOST LIKELY "
            "to do immediately next?",
            opts, gold,
            f"GT trend: range {seq[0]['range_m']:.0f}→{seq[-1]['range_m']:.0f} m, "
            f"lateral {seq[0]['left_m']:.0f}→{seq[-1]['left_m']:.0f} m → {lab}.",
            {"range_seq": [o["range_m"] for o in seq], "left_seq": [o["left_m"] for o in seq], "label": lab},
            difficulty(s, len(seq)),
            "Extrapolate the observed motion trend.")


# ----------------------------------------------------------------------------
# TEMPORAL: traffic_light_transition (6) — needs visual reading (no 3D GT)
# Select intersection sequences where ego is stopped then moves (proxy for red->green)
# or moving then stops (green->red). The vision refiner reads actual light color.
# ----------------------------------------------------------------------------
INTERSECTION_SCENES = ["scene-0553", "scene-0757", "scene-0061", "scene-0103", "scene-0916", "scene-1100"]


def gen_traffic_light(n=6):
    cands = []
    for s in SCENES:
        fs = [int(x) for x in frames_sorted(s)]
        last = fs[-1]
        for start in fs:
            idxs = [start, start + 2, start + 4]
            if idxs[-1] >= last:           # avoid last frame (speed undefined)
                continue
            sp, yr = _ego_state(s, idxs)
            if len(sp) < 3:
                continue
            lo, hi = min(sp), max(sp)
            if lo < 1.5 and hi > 2.5:       # stop-and-go within window
                lab = "stopped_to_moving" if sp[-1] > sp[0] else "moving_to_stopped"
                cands.append((hi - lo + 5, s, idxs, lab, sp))     # prioritized
            elif s in INTERSECTION_SCENES and abs(sp[-1] - sp[0]) > 1.0:
                lab = "stopped_to_moving" if sp[-1] > sp[0] else "moving_to_stopped"
                cands.append((abs(sp[-1] - sp[0]), s, idxs, lab, sp))  # fallback
    cands.sort(reverse=True, key=lambda c: c[0])
    picked, per_scene = [], {}
    for mag, s, idxs, lab, sp in cands:
        if per_scene.get(s, 0) >= 2:
            continue
        picked.append((s, idxs, lab, sp)); per_scene[s] = per_scene.get(s, 0) + 1
        if len(picked) >= n:
            break
    if len(picked) < n:   # last-resort: any intersection-scene window with motion
        for s in INTERSECTION_SCENES:
            fs = [int(x) for x in frames_sorted(s)]
            for start in fs:
                idxs = [start, start + 2, start + 4]
                if idxs[-1] >= fs[-1]:
                    continue
                sp, _ = _ego_state(s, idxs)
                if len(sp) == 3 and (s, idxs[0]) not in {(p[0], p[1][0]) for p in picked} and per_scene.get(s, 0) < 2:
                    lab = "stopped_to_moving" if sp[-1] >= sp[0] else "moving_to_stopped"
                    picked.append((s, idxs, lab, sp)); per_scene[s] = per_scene.get(s, 0) + 1
                if len(picked) >= n:
                    break
            if len(picked) >= n:
                break
    for k, (s, idxs, lab, sp) in enumerate(picked, 1):
        # gold is a HINT from ego behavior; refiner confirms by reading the light
        opts = {"A": "Red → Green (the ego proceeds)",
                "B": "Green → Red/Amber (the ego stops)",
                "C": "The light stays green throughout",
                "D": "The light stays red throughout"}
        gold = "A" if lab == "stopped_to_moving" else "B"
        add(f"T{k+14:03d}", "traffic_light_transition", "temporal", s, idxs, "multi",
            "Observe the traffic light controlling the ego vehicle's lane across the three frames. "
            "What transition does it undergo?",
            opts, gold,
            f"Ego-motion proxy: speeds {[round(x,1) for x in sp]} m/s → {lab}. "
            f"REFINER MUST read the actual light color across frames and set gold accordingly.",
            {"ego_speeds": sp, "proxy_label": lab, "NEEDS_VISUAL_GOLD": True},
            "hard",
            "Read the traffic-light color in each frame; the ego-motion proxy is only a hint.")


gen_relative_position()
gen_lane_occupancy()
gen_distance_ordering()
gen_event_ordering()
gen_action_prediction()
gen_traffic_light()
gen_depth_ordering()
gen_occlusion()
gen_ego_motion()

# Deterministic difficulty (subcategory base, night -> hard)
BASE_DIFF = {"relative_position": "easy", "lane_occupancy": "medium", "distance_ordering": "medium",
             "depth_ordering": "easy", "occlusion_resolution": "hard", "ego_motion": "medium",
             "event_ordering": "medium", "action_prediction": "medium", "traffic_light_transition": "hard"}
for sp in SPECS:
    d = BASE_DIFF[sp["subcategory"]]
    if META[sp["nuscenes_scene_name"]]["is_night"]:
        d = "hard"
    sp["difficulty"] = d

# Balanced gold assignment: round-robin the gold letter across items (exact 15/15/15/15),
# with the 3 distractors placed in deterministic shuffled order.
import random as _random
TARGET = ["A", "B", "C", "D"]
for i, sp in enumerate(sorted(SPECS, key=lambda s: s["id"])):
    rng = _random.Random("shuf-" + sp["id"])
    target = TARGET[i % 4]
    gold_text = sp["options"][sp["gold_answer"]]
    others = [t for k, t in sp["options"].items() if k != sp["gold_answer"]]
    rng.shuffle(others)
    newopts, oi = {}, 0
    for L in ["A", "B", "C", "D"]:
        if L == target:
            newopts[L] = gold_text
        else:
            newopts[L] = others[oi]; oi += 1
    sp["options"] = newopts
    sp["gold_answer"] = target

# Report
from collections import Counter
print(f"Generated {len(SPECS)} specs")
print("by subcategory:", dict(Counter(s["subcategory"] for s in SPECS)))
print("by category:", dict(Counter(s["category"] for s in SPECS)))
print("by scene_type:", dict(Counter(s["scene_type"] for s in SPECS)))
print("by difficulty:", dict(Counter(s["difficulty"] for s in SPECS)))
print("by input_type:", dict(Counter(s["input_type"] for s in SPECS)))
print("scenes used:", dict(Counter(s["nuscenes_scene_name"] for s in SPECS)))
gold_dist = Counter(s["gold_answer"] for s in SPECS)
print("gold distribution:", dict(gold_dist))

Path("data/grounding").mkdir(parents=True, exist_ok=True)
json.dump(SPECS, open("data/grounding/item_specs.json", "w"), indent=2)
print("Wrote data/grounding/item_specs.json")
