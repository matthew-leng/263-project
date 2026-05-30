# Are VLMs Ready to Drive? — AD-VQA60

**CS 263 Group Project** · Allen Wang, Jack He, Liwu Yu, Ziyang Leng
**Topic:** Evaluating the Limitations of Generative Models in Complex Applications

A spatial / temporal / 3D evaluation of Vision-Language Models on nuScenes
autonomous-driving scenes. We build **AD-VQA60**, a 60-item multiple-choice
benchmark whose gold answers are **derived from nuScenes 3D ground-truth
annotations** (object positions, ranges, visibility, ego CAN-bus motion) and then
**verified against the real camera frames**, and we score VLMs along four axes:
accuracy, hallucination, faithfulness, and answer–reasoning consistency.

| Category | Subcategories (7/7/6) | # |
|----------|----------------------|---|
| **Spatial**  | relative_position, lane_occupancy, distance_ordering | 20 |
| **Temporal** | event_ordering, action_prediction, traffic_light_transition | 20 |
| **3D**       | depth_ordering, occlusion_resolution, ego_motion | 20 |

**Models (local, open):** `Qwen2-VL-7B-Instruct` (dense) and
`Qwen3-VL-30B-A3B-Instruct` (MoE). `GPT-4o` is supported as an optional closed
baseline (needs an API key). **Prompts:** a `baseline` vanilla chain-of-thought
and a `grounded` remedy that forces the model to enumerate what it actually sees
(with position/distance) before reasoning.

---

## Why the dataset is built this way

VLM driving benchmarks are easy to get *wrong*: if QA items are written without
looking at the pixels, gold answers describe an imaginary scene and the metrics
become meaningless (a hallucination probe that says "no bus" when a bus is
visible *rewards* hallucination). To avoid this, **every gold answer here is
computed from nuScenes 3D annotations**, not authored by hand:

- *relative_position / lane_occupancy* — from each object's lateral offset and
  projected image position relative to the ego vehicle.
- *distance_ordering / depth_ordering* — from euclidean range to ego.
- *occlusion_resolution* — from 2D-box containment + nuScenes visibility level.
- *ego_motion / event_ordering / action_prediction* — from ego speed/yaw (CAN bus)
  and per-instance trajectories across keyframes.
- *traffic_light_transition* — the one signal nuScenes lacks; read from the frames
  during verification.

A verification pass (one vision agent per item) then confirms each question is
visually answerable, extracts the `visual_elements` actually present (used by the
faithfulness metric), and reads traffic-light state. POPE probes are generated
only for categories that are *provably* present (prominent in CAM_FRONT) or
*provably* absent (not in the scene at all), so the hallucination metric is sound
(`scripts/validate_dataset.py` checks 0 POPE/GT contradictions).

---

## Setup

```bash
conda activate 26w-cs263-proj          # env with torch, transformers, nuscenes-devkit, ...
pip install -r requirements.txt        # if starting fresh
cp .env.example .env                   # only needed for GPT-4o / GPT-judge metrics
```

### Data (nuScenes)

nuScenes **trainval** is expected at `/p0/data_ssd/matthew/nuscenes` (override with
`--dataroot` or `$NUSCENES_DATAROOT`). Materialize the 10 scenes AD-VQA60 uses
(symlinks, no copy):

```bash
python scripts/setup_nuscenes.py        # -> data/images/nuscenes/<scene>/CAM_FRONT/frame_NNNN.jpg
python scripts/validate_dataset.py       # balance + image + POPE/GT-consistency checks
```

---

## Reproducing the benchmark (optional — `data/dataset.json` is committed)

```bash
python scripts/nuscenes_grounding.py --all-frames \
    --out data/grounding/scene_annotations_all.json   # extract 3D GT per keyframe
python scripts/build_specs.py                          # GT-derived questions/gold/POPE
# verification + assembly is done via the dynamic workflow; the final result is:
python scripts/assemble_dataset.py --verdicts <workflow_output.json>
```

## Running the evaluation

```bash
# both local models, both prompt variants, all 60 items
python scripts/run_evaluation.py --model qwen2vl qwen3vl --prompt baseline grounded --no-llm-judge

# single model / category / resume
python scripts/run_evaluation.py --model qwen2vl --prompt baseline --category spatial
python scripts/run_evaluation.py --model qwen3vl --prompt grounded --resume

# GPT-4o (needs OPENAI_API_KEY); drop --no-llm-judge to use the GPT judge for
# faithfulness/consistency instead of the heuristic fallback
python scripts/run_evaluation.py --model gpt4o --prompt baseline
```

Results are written to `results/<model>/<prompt_mode>/{raw_results,metrics_summary,per_entry_metrics}.json`
(crash-safe: each entry is saved as it completes; `--resume` continues).

## Figures and tables

```bash
python scripts/analyze_results.py        # -> results/analysis/*.png, results_table.{csv,tex}
```

---

## Metrics

- **Accuracy** — MCQ exact-match, split by category / subcategory / scene type /
  difficulty / single-vs-multi-frame.
- **Hallucination** — POPE-style false-positive rate on adversarial object probes
  (probes derived from 3D GT, so a "yes" answer to an absent object is a true hallucination).
- **Faithfulness** — does the chain-of-thought cite only `visual_elements` that are
  actually present? (GPT-judge when a key is set, keyword-overlap heuristic otherwise.)
- **Consistency** — does the reasoning logically support the chosen answer?

## Repository layout

```
data/dataset.json              # AD-VQA60 (60 grounded items)
data/grounding/                # 3D-GT extraction + item specs (provenance)
src/dataset.py                 # loader / filter / image check
src/models/{base,gpt4o,qwen2vl,qwen3vl}.py
src/metrics/{accuracy,hallucination,faithfulness,consistency}.py
src/evaluation/evaluator.py    # main loop, crash recovery, metric aggregation
scripts/setup_nuscenes.py      # extract frames for the 10 scenes (trainval, symlink)
scripts/nuscenes_grounding.py  # 3D GT per keyframe (positions, visibility, ego motion)
scripts/build_specs.py         # GT-derived question/gold/POPE generation
scripts/assemble_dataset.py    # merge specs + visual verification -> dataset.json
scripts/validate_dataset.py    # QC: balance, images, POPE/GT consistency
scripts/run_evaluation.py      # CLI entry point
scripts/analyze_results.py     # figures + LaTeX tables
```

## Citing the datasets

```
nuScenes:    Caesar et al., CVPR 2020.
DriveLM:     Sima et al., ECCV 2024.
NuScenes-QA: Qian et al., AAAI 2024.
DriveBench:  Xie et al., ICCV 2025.
```
