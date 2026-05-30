# AD-VQA60 — methodology notes (for the final report)

These notes document how the benchmark and evaluation were built, so the report
(extending the midterm) can describe the approach precisely.

## 0. Problem found in the initial draft
The first `data/dataset.json` (60 items) was authored **without the images**: all
89 image paths were missing, and the QA invented colored vehicles ("yellow taxi",
"red/green/blue bus") absent from the real frames. Cross-checking against nuScenes
3D annotations showed **55/135 (41%) of POPE probes contradicted ground truth**
(they answered "no" to objects that are actually visible), which would *invert* the
hallucination metric. Conclusion: the benchmark had to be rebuilt grounded.

## 1. Data
- nuScenes **v1.0-trainval**; the 10 scenes referenced are the standard mini scenes
  (scene-0061/0103/0553/0655/0757/0796/0916/1077/1094/1100), a subset of trainval.
- `setup_nuscenes.py` symlinks CAM_FRONT keyframes (`frame_NNNN` = keyframe index).
- 3 of the 10 scenes are night (1077, 1094-rainy, 1100); the rest are day-urban
  (Singapore / Boston). nuScenes has no real "highway", so scene types are urban vs night.

## 2. Ground-truth extraction (`nuscenes_grounding.py`)
Per keyframe we record, in the EGO frame: every annotated object's category,
instance token, attribute, forward/lateral offset, euclidean range, projected 2D
box, nuScenes visibility level, and `in_cam_front`; plus ego speed and yaw-rate
(finite-difference of ego pose). This is the authoritative signal for gold answers.

## 3. GT-derived question generation (`build_specs.py`)
Gold answers are computed from the GT, not authored:
- **relative_position** — side (left/center/right) of the nearest vehicle by its
  *projected image x-position* (not raw lateral offset — depth changes the angle).
- **lane_occupancy** — adjacent-lane occupancy from lateral offset bands (|y|∈[1.8,5.6]),
  restricted to close, clearly-visible vehicles.
- **distance_ordering / depth_ordering** — near→far order by range; referents named by
  left-to-right image position; all referents required visible (close + non-tiny box).
- **occlusion_resolution** — a far, low-visibility vehicle whose 2D box is >60% contained
  behind a bigger, closer one ⇒ "occluded vehicle is farther".
- **ego_motion** — speed/yaw bands (stationary / straight / braking / turning).
- **event_ordering / action_prediction** — per-instance trajectory of the *lead* vehicle
  (nearest, prominent, trackable across 3 keyframes ~1 s apart): approaching / receding /
  crossing / constant, and its likely next action.
- **traffic_light_transition** — selected at intersections via an ego stop/go proxy; the
  actual light state is read from the frames in verification (no 3D GT exists).
Design choices: options shuffled to an exact 15/15/15/15 gold balance (constant-answer
baseline ≈ chance); difficulty = subcategory base, night ⇒ hard; POPE probes use only
*prominently present* (yes) or *scene-absent* (no) categories.

## 4. Visual verification (dynamic workflow, 60 parallel vision agents)
One agent per item reads the actual CAM_FRONT frame(s) and returns: answerable?,
issue, `visible_elements` (used by the faithfulness metric), a cross-check answer,
and the traffic-light state. Gold for objective subcategories stays GT-derived; the
verifier only (a) confirms visual answerability, (b) supplies visible_elements, and
(c) sets traffic-light gold. `assemble_dataset.py` merges this into `dataset.json`.

## 5. Validation (`validate_dataset.py`)
Final dataset: 60 items, balanced 20/20/20 (subcats 7/7/6), 18 night / 42 urban,
gold ≈ uniform, 112/112 images present, `visual_elements` on all items, and
**0 POPE/GT contradictions** (vs 55 in the draft). Gold provenance: 54 nuScenes-3D-GT,
6 traffic-light-from-frames.

## 6. Models & prompts
- `Qwen2-VL-7B-Instruct` (dense 7B) and `Qwen3-VL-30B-A3B-Instruct` (MoE, 30B/3B active),
  both local on one RTX PRO 6000 (greedy decoding). GPT-4o supported as optional closed
  baseline. (Note: Qwen3-VL's MoE needs the "eager" experts kernel on Blackwell — the
  optimized grouped_mm kernel requires CUDA cc 9.0.)
- **baseline** prompt: vanilla CoT (REASONING then ANSWER).
- **grounded** prompt (the remedy): first enumerate the agents actually visible with
  position + distance, then reason only over that grounded list. Tests whether forcing
  perceptual grounding reduces language-prior errors.

## 7. Metrics
accuracy (exact-match, sliced), hallucination (POPE FP-rate on adversarial probes),
faithfulness (CoT cites only present visual_elements), consistency (reasoning supports
the answer). Faithfulness/consistency use a GPT judge when a key is set, else a keyword
heuristic. Accuracy and hallucination are exact and key-free.

## Key results
(see `results/analysis/` — filled after the eval run)
