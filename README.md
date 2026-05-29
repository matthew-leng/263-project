# CS 263 Group Project: VLM Evaluation on Autonomous Driving Scenes

**Group**: Allen Wang, Jack He, Liwu Yu, Ziyang Leng  
**Topic**: Evaluating the Limitations of Generative Models in Complex Applications

---

## Overview

This benchmark evaluates state-of-the-art Vision-Language Models (VLMs) on three competencies
critical for autonomous driving:

| Category | Subcategories | # Entries |
|----------|--------------|-----------|
| **Spatial** | relative_position, lane_occupancy, distance_ordering | 20 |
| **Temporal** | event_ordering, action_prediction, traffic_light_transition | 20 |
| **3D** | depth_ordering, occlusion_resolution, ego_motion | 20 |

**Models evaluated**: GPT-4o (OpenAI API) · Qwen2-VL-7B-Instruct (local)

**Metrics**:
- **Accuracy** — Per-category MCQ exact-match (also split by scene type, difficulty, input type)
- **Faithfulness** — Does the chain-of-thought cite visual elements actually present? (GPT-4o-mini judge)
- **Hallucination** — POPE-style false-positive rate on adversarial object probes
- **Consistency** — Does the reasoning logically support the stated answer? (GPT-4o-mini judge)

---

## Project Structure

```
263project/
├── data/
│   ├── dataset.json          # 60 annotated QA entries
│   └── images/nuscenes/      # Populated by setup_nuscenes.py
├── src/
│   ├── dataset.py            # Dataset loading & filtering
│   ├── models/
│   │   ├── base.py           # Prompt builder, response parser
│   │   ├── gpt4o.py          # GPT-4o wrapper + GPT-4o-mini judge
│   │   └── qwen2vl.py        # Qwen2-VL wrapper (HuggingFace)
│   ├── metrics/
│   │   ├── accuracy.py       # MCQ accuracy (per category / difficulty / scene)
│   │   ├── faithfulness.py   # Faithfulness score (LLM judge + keyword fallback)
│   │   ├── hallucination.py  # POPE-style hallucination rate
│   │   └── consistency.py    # Answer–reasoning consistency score
│   └── evaluation/
│       └── evaluator.py      # Main loop, crash-recovery, metric aggregation
├── scripts/
│   ├── setup_nuscenes.py     # Extract frames from nuScenes mini
│   ├── prepare_dataset.py    # Verify / repair image paths in dataset.json
│   ├── run_evaluation.py     # CLI entry point for running evaluations
│   └── analyze_results.py   # Generate plots + LaTeX tables for the paper
└── results/                  # Auto-created; one sub-dir per model
```

---

## Setup

### 1. Install dependencies

```bash
cd 263project
python -m venv .venv && source .venv/bin/activate   # or conda
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY
```

### 3. Download nuScenes mini (one-time)

1. Register (free) at https://www.nuscenes.org/nuscenes#download
2. Download **"Mini split"** (~4 GB) and extract it somewhere, e.g. `~/data/nuscenes`
3. Run the setup script to populate `data/images/`:

```bash
python scripts/setup_nuscenes.py --dataroot ~/data/nuscenes --version v1.0-mini
```

Or set an environment variable:
```bash
export NUSCENES_DATAROOT=~/data/nuscenes
python scripts/setup_nuscenes.py
```

Verify coverage:
```bash
python scripts/prepare_dataset.py --mode verify
```

---

## Running the Evaluation

### Evaluate GPT-4o on all 60 entries

```bash
python scripts/run_evaluation.py --model gpt4o
```

### Evaluate Qwen2-VL (requires GPU, ~16 GB VRAM)

```bash
python scripts/run_evaluation.py --model qwen2vl
```

### Evaluate both models

```bash
python scripts/run_evaluation.py --model gpt4o qwen2vl
```

### Restrict to one category

```bash
python scripts/run_evaluation.py --model gpt4o --category spatial
```

### Resume an interrupted run

```bash
python scripts/run_evaluation.py --model gpt4o --resume
```

### Skip entries with missing images (quick test)

```bash
python scripts/run_evaluation.py --model gpt4o --skip-missing
```

### Use heuristic metrics only (no GPT-4o-mini judge)

```bash
python scripts/run_evaluation.py --model gpt4o --no-llm-judge
```

---

## Generating Figures and Tables

```bash
python scripts/analyze_results.py
```

Outputs to `results/analysis/`:
- `accuracy_by_category.png`
- `accuracy_by_difficulty.png`
- `accuracy_by_scene_type.png`
- `hallucination_by_category.png`
- `metrics_heatmap.png`
- `results_table.csv`
- `results_table.tex` ← paste directly into LaTeX paper
- `comparison_summary.json`

---

## Dataset Format

Each entry in `data/dataset.json`:

```json
{
  "id": "S001",
  "category": "spatial",
  "subcategory": "relative_position",
  "question": "Which vehicle is in the immediate left adjacent lane?",
  "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
  "gold_answer": "A",
  "rationale": "...",
  "scene_type": "urban",
  "difficulty": "easy",
  "input_type": "single",
  "nuscenes_scene_name": "scene-0061",
  "image_paths": ["data/images/nuscenes/scene-0061/CAM_FRONT/frame_0000.jpg"],
  "visual_elements": ["yellow taxi", "white sedan", ...],
  "pope_probes": [
    {"question": "Is there a bus visible?", "answer": "no"},
    ...
  ]
}
```

- **S001–S020**: Spatial entries
- **T001–T020**: Temporal entries (T001–T007 use multi-frame inputs)
- **D001–D020**: 3D entries

---

## Model Prompt Format

Each model receives:

```
You are evaluating a driving scene for an autonomous driving safety benchmark.
Examine the provided image(s) carefully.

Question: <question>

Options:
A) ...
B) ...
C) ...
D) ...

Instructions:
1. Describe what you observe that is relevant to the question.
2. Analyze the visual evidence step by step.
3. Select the best answer.

Respond in EXACTLY this format:
REASONING: <step-by-step analysis>
ANSWER: <A/B/C/D>
```

---

## Division of Work

| Team Member | Responsibility |
|-------------|---------------|
| Allen Wang | Spatial subset (S001–S020): annotation verification, category analysis |
| Jack He | Temporal subset (T001–T020): multi-frame prompts, annotation verification |
| Liwu Yu | 3D subset (D001–D020): depth/occlusion annotation, ego-motion analysis |
| Ziyang Leng | Evaluation pipeline, metric implementation, result aggregation, report lead |

---

## Citing the Datasets

```
nuScenes: Caesar et al., CVPR 2020.
DriveLM: Sima et al., ECCV 2024.
NuScenes-QA: Qian et al., AAAI 2024.
```
