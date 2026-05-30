# Are VLMs Ready to Drive? A Spatial, Temporal, and 3D Evaluation of VLMs on Autonomous-Driving Scenes

**Allen Wang, Jack He, Liwu Yu, Ziyang Leng**
University of California, Los Angeles
CS263 Final Project (Course Project Idea 1: Evaluating Limitations of Generative Models)

---

## Abstract

Vision–language models (VLMs) are increasingly proposed as perception–reasoning
modules for autonomous driving, yet recent work shows they often produce
confident answers even when the visual input is degraded or absent. To study
this rigorously we introduce **AD-VQA60**, a 60-item multiple-choice benchmark
over nuScenes driving scenes in which *every* gold answer is derived from
nuScenes 3D ground-truth annotations (object positions, ranges, visibility,
ego CAN-bus speed and yaw-rate, per-instance trajectories, and 2D-box
occlusion) and then verified against the real camera frames. The benchmark is
balanced across three reasoning axes — spatial (20), temporal (20), and 3D
(20) — and stratified by day/night and single-/multi-frame input. The central
methodological contribution is the *grounded-construction* pipeline itself: an
initial hand-drafted version of the QA, written without viewing the frames,
fabricated objects and had **41% of its POPE hallucination probes contradicting
ground truth**, which would have inverted the hallucination metric; the
ground-truth-grounded reconstruction yields **0 ground-truth contradictions**.
We evaluate three VLMs — two local open models, Qwen2-VL-7B-Instruct (dense 7B)
and Qwen3-VL-30B-A3B-Instruct (Mixture-of-Experts, 30B total / ~3B active), and
one closed baseline, GPT-4o (via the OpenAI API) — under a baseline
chain-of-thought prompt and a *grounded* prompt that forces explicit perceptual
enumeration before reasoning. All three models remain far from competent
(40–55% baseline vs. 25% chance), and capability is *axis-dependent*: in
aggregate GPT-4o (55%) > Qwen3-VL (45%) > Qwen2-VL (40%) at baseline, but the
ranking flips across axes (Qwen3-VL is best at 3D, Qwen2-VL best at depth
ordering, GPT-4o best at distance ordering and traffic lights), so a scalar
leaderboard hides real trade-offs. Lane-occupancy reasoning is at or near chance
for *all three* models. Qualitatively the models perceive objects but misjudge
spatial relations; a gpt-4o-mini judge finds only moderate faithfulness
(0.46–0.71). Our headline finding is that the grounded-prompt remedy is **not
universal**: it helps the two open models (+10.0 / +6.7 points) but *hurts*
GPT-4o (−10.9), suggesting explicit enumeration corrects ungrounded language-prior
reasoning but over-constrains an already well-grounded strong model.

---

## 1. Introduction

Autonomous-driving systems must reason about *where* objects are (spatial
layout, lane membership), *how* the scene evolves (temporal dynamics, agent
intent), and *how far* things are (depth, occlusion, ego-motion). General-purpose
VLMs are an attractive candidate for this reasoning because they couple a strong
language model with a visual encoder and can answer free-form questions about a
scene. A central concern, however, is whether their answers are *grounded* in the
image or driven by language priors. DriveBench (Xie et al., ICCV 2025) shows that
driving VLMs frequently give confident, plausible-sounding answers even when the
visual input is degraded or entirely removed — a failure mode that is dangerous
in a safety-critical setting.

Our midterm proposed a four-metric, axis-stratified evaluation of VLMs on
nuScenes/DriveLM-style QA, combining accuracy with hallucination, faithfulness,
and answer–reasoning consistency. This final report extends that proposal in two
ways. First, and most importantly, we identify a *benchmark-construction* failure
that undermines naive evaluation: when QA is authored without consulting the
actual frames, the "ground truth" itself is unreliable — in our case fabricating
objects and inverting nearly half the hallucination probes. We therefore develop
**AD-VQA60**, a benchmark whose gold answers are computed directly from nuScenes
3D annotations and ego CAN-bus signals, and then verified against the camera
frames. Second, we go beyond measurement to a *remedy*: a grounded prompt that
forces the model to enumerate the agents it actually sees (with coarse position
and distance) before reasoning, testing whether part of the failure is ungrounded
language-prior reasoning that explicit perception can correct.

We make the following contributions:

1. **AD-VQA60**, a 60-item MCQ benchmark over nuScenes whose gold answers are
   derived from 3D ground truth and verified against frames (Section 3) — the
   main methodological novelty over the midterm.
2. A documented data-integrity finding (41% of an ungrounded draft's probes
   contradicting ground truth → 0 after grounded reconstruction) that motivates
   the construction pipeline.
3. A four-metric evaluation of three VLMs — two open (Qwen2-VL-7B, Qwen3-VL-30B)
   and one closed (GPT-4o) — under baseline and grounded prompts, with
   per-subcategory and slice-level analysis (Sections 6–7).

---

## 2. Related Work

**VLM hallucination and ungrounded answers.** DriveBench (Xie et al., ICCV 2025)
demonstrates that driving VLMs answer confidently even when the image is corrupted
or absent, indicating heavy reliance on language priors rather than perception.
POPE (Li et al., EMNLP 2023) formalizes object-hallucination measurement as a
binary probing task (asking whether a given object is present) and reports
false-positive rates; we adopt this protocol for our hallucination metric.

**Spatial reasoning in VLMs.** Kamath et al. (EMNLP 2023, "What's up with VLMs?")
show that VLMs struggle with basic spatial relations (left/right, above/below)
even when objects are correctly recognized. Tong et al. (CVPR 2024, "Eyes Wide
Shut") show systematic visual shortcomings of multimodal LLMs on perception
details that humans find trivial. These motivate our spatial and 3D axes, where
we find an analogous recognition-vs-reasoning gap.

**Driving data and VLMs.** nuScenes (Caesar et al., CVPR 2020) provides
multi-sensor driving data with 3D bounding-box annotations and ego pose,
enabling ground-truth-derived QA. We build on the open Qwen2-VL family (Wang et
al., 2024) as our open subjects — a dense 7B model and a 30B/3B-active
Mixture-of-Experts model — and compare them against GPT-4o, a leading closed
model, as a strong proprietary baseline.

Relative to this prior work, our contribution is methodological: we ground the
*benchmark itself* in 3D annotations rather than human authoring, and we pair
measurement with a perceptual-grounding prompt remedy.

---

## 3. AD-VQA60 Benchmark Construction

This section is the methodological centerpiece. The pipeline proceeds in four
stages: (3.1) the data-integrity problem that motivates grounding, (3.2)
ground-truth extraction, (3.3) GT-derived question generation, and (3.4) visual
verification and validation.

### 3.1 The data-integrity problem

Our first draft of AD-VQA60 was authored *without the images*. Inspection
revealed two failures. First, all 89 referenced image paths were missing, so the
authoring relied on imagination rather than observation. Second, the questions
invented objects that do not appear in the real frames — for example colored
vehicles such as a "yellow taxi" and "red/green/blue bus." Most consequentially,
when we cross-checked the draft's POPE hallucination probes against nuScenes 3D
annotations, **55 of 135 probes (41%) contradicted ground truth**: they answered
"no" to objects that are in fact visible. Because the hallucination metric scores
a model as hallucinating when it asserts a "no"-labeled object is present, a
benchmark whose "no" labels are themselves wrong would *invert* the metric —
rewarding models for missing real objects. This finding forced a rebuild:
a benchmark used to measure grounding must itself be grounded.

### 3.2 Ground-truth extraction

We use nuScenes v1.0-trainval, restricted to the ten standard mini-split scenes
(scene-0061, 0103, 0553, 0655, 0757, 0796, 0916, 1077, 1094, 1100), a subset of
trainval. Three scenes are night (1077, 1094-rainy, 1100) and the remainder are
day-urban (Singapore / Boston); nuScenes contains no true highway, so our scene
types are *urban* vs *night*. A setup script symlinks CAM_FRONT keyframes
(indexed `frame_NNNN`).

For each keyframe, the grounding extractor records, in the ego frame, every
annotated object's category, instance token, attribute, forward/lateral offset,
Euclidean range, projected 2D box, nuScenes visibility level, and whether it
falls inside CAM_FRONT; it also computes ego speed and yaw-rate by
finite-differencing the ego pose. This per-frame record is the authoritative
signal from which gold answers are computed.

### 3.3 GT-derived question generation

Gold answers are *computed* from the extracted ground truth, not authored. Each
subcategory has a deterministic rule:

- **relative_position** — the side (left / center / right) of the nearest vehicle
  by its *projected image x-position* (not raw lateral offset, since depth changes
  the viewing angle).
- **lane_occupancy** — adjacent-lane occupancy from lateral-offset bands
  (|y| ∈ [1.8, 5.6] m), restricted to close, clearly visible vehicles.
- **distance_ordering / depth_ordering** — near→far order by range; referents are
  named by their left-to-right image position and are required to be visible
  (close, non-tiny box).
- **occlusion_resolution** — a far, low-visibility vehicle whose 2D box is >60%
  contained behind a bigger, closer one yields "the occluded vehicle is farther."
- **ego_motion** — speed/yaw bands mapped to stationary / straight / braking /
  turning.
- **event_ordering / action_prediction** — the per-instance trajectory of the
  *lead* vehicle (nearest, prominent, trackable across three keyframes ~1 s apart):
  approaching / receding / crossing / constant, and its likely next action.
- **traffic_light_transition** — items selected at intersections via an ego stop/go
  proxy; the *actual* light state is read from the frames during verification
  (Section 3.4), because nuScenes provides no traffic-light 3D annotation.

Two design choices support sound evaluation. Options are shuffled to an exact
15/15/15/15 gold balance across A/B/C/D, so a constant-answer baseline scores
≈ chance (25%). Difficulty is set by subcategory base rate, with night items
promoted to *hard*. POPE probes use only *prominently present* categories
(labeled "yes") or *scene-absent* categories (labeled "no"), avoiding ambiguous
borderline objects.

### 3.4 Visual verification and validation

Because the one signal nuScenes lacks (traffic-light state) and the question of
visual *answerability* both require the pixels, we run a verification pass: one
vision agent per item reads the actual CAM_FRONT frame(s) and returns whether the
item is answerable, any issue, a list of `visible_elements` (later consumed by the
faithfulness metric), an independent cross-check answer, and the observed
traffic-light state. For objective subcategories the gold stays GT-derived; the
verifier only (a) confirms visual answerability, (b) supplies the visible-element
list, and (c) sets the traffic-light gold. An assembly step merges this into the
final `dataset.json`.

Validation confirms the rebuilt benchmark: 60 items, balanced 20/20/20 across axes
(subcategories 7/7/6), 18 night / 42 urban, gold approximately uniform across
A/B/C/D (A=17, B=15, C=15, D=13), all referenced images present, `visual_elements`
on every item, and **0 POPE/ground-truth contradictions** (versus 55 in the draft).
Gold provenance is 54 items from nuScenes 3D ground truth and 6 traffic-lights read
from frames. The final composition is summarized in Table 1.

**Table 1. AD-VQA60 composition (60 items).**

| Axis | Count | Subcategories (n) |
|---|---|---|
| Spatial | 20 | relative_position (7), lane_occupancy (7), distance_ordering (6) |
| Temporal | 20 | event_ordering (7), action_prediction (7), traffic_light_transition (6) |
| 3D | 20 | depth_ordering (7), occlusion_resolution (7), ego_motion (6) |
| Scene | — | night (18), urban-day (42) |
| Input | — | single-frame (34), multi-frame (26) |
| Source | — | nuScenes v1.0-trainval, 10 mini-split scenes |

---

## 4. Metrics

We evaluate along four axes. Accuracy and hallucination are exact and objective;
faithfulness and consistency are scored by a small LLM judge (gpt-4o-mini).

- **Accuracy** — exact-match correctness on the MCQ, reported overall and sliced
  by axis, subcategory, scene type, input type, and difficulty.
- **Hallucination** — POPE-style false-positive rate on adversarial object probes
  derived from 3D ground truth (asserting that a scene-absent object is present).
  Probes are scored independently of the MCQ prompt.
- **Faithfulness** — whether the chain-of-thought is grounded in objects actually
  present in the scene; scored by a gpt-4o-mini judge against the verified
  `visual_elements` list for each item, for all three models.
- **Answer–reasoning consistency** — whether the stated reasoning supports the
  selected answer; also scored by the gpt-4o-mini judge.

Accuracy and hallucination are exact and require no judge; faithfulness and
consistency are produced by a small (gpt-4o-mini) LLM judge and should be read as
moderate-fidelity proxies rather than exact measurements.

---

## 5. Experimental Setup

**Models.** We evaluate three VLMs. Two are local open models: Qwen2-VL-7B-Instruct
(dense, 7B parameters) and Qwen3-VL-30B-A3B-Instruct (Mixture-of-Experts, 30B total
with ~3B active per token). The third is **GPT-4o**, a leading closed model, run
via the OpenAI API (`gpt-4o`) as a proprietary baseline. GPT-4o is decoded greedily
(temperature 0) with images passed at high detail; the full API run cost
approximately \$1.90.

**Prompts.** We use two conditions. The **baseline** prompt is a vanilla
chain-of-thought that elicits REASONING then ANSWER. The **grounded** prompt (the
remedy) first forces the model to enumerate the agents it actually sees, with a
coarse position and distance for each, and then to reason only over that grounded
list — testing whether explicit perceptual grounding reduces language-prior errors.

**Hardware and decoding.** The two open models run locally on a single RTX PRO 6000
with greedy decoding for determinism. (On the Blackwell GPU, the Qwen3-VL MoE
requires the "eager" experts kernel, as the optimized grouped-matmul kernel needs
CUDA compute capability 9.0.) GPT-4o is queried remotely through the OpenAI API
under the same greedy/temperature-0 setting.

---

## 6. Results

Table 2 reports the main results. Chance is 25%. Hallucination is identical across
prompt conditions for each model because the POPE probes are scored separately from
the MCQ prompt.

**Table 2. Main results on AD-VQA60.** Accuracy by axis, plus faithfulness,
hallucination (FP-rate), and consistency.

| Model | Prompt | Overall | Spatial | Temporal | 3D | Faithful | Halluc. | Consist. |
|---|---|---|---|---|---|---|---|---|
| Qwen2-VL-7B | baseline | 40.0% | 45% | 40% | 35% | 0.56 | 12.5% | 0.63 |
| Qwen2-VL-7B | grounded | 50.0% | 50% | 45% | 55% | 0.71 | 12.5% | 0.63 |
| Qwen3-VL-30B-A3B | baseline | 45.0% | 35% | 35% | 65% | 0.46 | 7.0% | 0.94 |
| Qwen3-VL-30B-A3B | grounded | 51.7% | 45% | 40% | 70% | 0.48 | 7.0% | 0.88 |
| GPT-4o | baseline | 55.0% | 55% | 50% | 60% | 0.61 | 10.2% | 0.84 |
| GPT-4o | grounded | 44.1% | 40% | 47% | 45% | 0.68 | 10.9% | 0.93 |

Chance = 25%. Hallucination is identical across prompt conditions per model because
POPE probes are scored separately from the MCQ prompt. GPT-4o-grounded accuracy is
over 59 scored items — one response did not yield a parseable answer.

Figure `accuracy_by_category.png` plots accuracy by axis for all three models, and
`hallucination_by_category.png` shows the per-axis hallucination breakdown. The
overall metric landscape is summarized in `metrics_heatmap.png`.

![MCQ accuracy by reasoning axis under the baseline prompt, all three models; chance is 25%.](../results/analysis/accuracy_by_category.png){width=72%}

![POPE hallucination rate (false-positive rate on scene-absent object probes) by axis; lower is better.](../results/analysis/hallucination_by_category.png){width=72%}

![Per-axis landscape of all four metrics for each model (baseline prompt).](../results/analysis/metrics_heatmap.png){width=98%}

### 6.1 Per-subcategory accuracy

Table 3 reports baseline accuracy per subcategory for all three models (figure
`accuracy_by_subcategory.png`). We stress that each cell contains only N = 6–7
items, so these values are indicative rather than statistically tight.

**Table 3. Baseline accuracy by subcategory (N = 6–7 per cell).**

| Subcategory | Qwen2-VL-7B | Qwen3-VL-30B-A3B | GPT-4o |
|---|---|---|---|
| relative_position | 86% | 71% | 71% |
| lane_occupancy | 14% | 14% | 29% |
| distance_ordering | 33% | 17% | 67% |
| event_ordering | 43% | 29% | 43% |
| action_prediction | 57% | 57% | 57% |
| traffic_light_transition | 17% | 17% | 50% |
| depth_ordering | 86% | 43% | 29% |
| occlusion_resolution | 0% | 100% | 100% |
| ego_motion | 17% | 50% | 50% |

![Baseline accuracy by subcategory (N = 6-7 items per cell), all three models.](../results/analysis/accuracy_by_subcategory.png){width=98%}

### 6.2 Slice analysis

Table 4 reports accuracy slices as baseline → grounded for all three models; the
per-condition comparison is visualized in `remedy_baseline_vs_grounded.png`. The
baseline-prompt accuracy underlying the left of each cell is plotted by difficulty
(`accuracy_by_difficulty.png`), input type (`accuracy_by_input_type.png`), and scene
type (`accuracy_by_scene_type.png`).

![The grounded-prompt remedy (baseline to grounded) per model and axis; faint bars are baseline, the solid overlay and arrow mark the grounded result.](../results/analysis/remedy_baseline_vs_grounded.png){width=82%}

![Baseline accuracy by difficulty for all three models.](../results/analysis/accuracy_by_difficulty.png){width=72%}

**Table 4. Accuracy by slice (baseline → grounded).**

| Slice | Qwen2-VL-7B | Qwen3-VL-30B-A3B | GPT-4o |
|---|---|---|---|
| night | 39% → 61% | 56% → 44% | 56% → 44% |
| urban | 40% → 45% | 40% → 55% | 55% → 44% |
| multi-frame | 35% → 46% | 38% → 42% | 50% → 48% |
| single-frame | 44% → 53% | 50% → 59% | 59% → 41% |
| easy | 75% → 88% | 38% → 50% | 25% → 12% |
| medium | 43% → 43% | 30% → 43% | 48% → 39% |
| hard | 28% → 45% | 59% → 59% | 69% → 57% |

---

## 7. Analysis & Discussion

**Finding 1: Even on a clean, GT-grounded benchmark, all three VLMs are far from
competent.** Baseline overall accuracy is 40.0% (Qwen2-VL-7B), 45.0%
(Qwen3-VL-30B), and 55.0% (GPT-4o) — well above the 25% chance floor, but the best
model is correct only 55% of the time, far below usable competence. Because
AD-VQA60's gold answers are derived from 3D annotations and verified against frames,
this gap cannot be attributed to noisy labels: driving spatial/temporal/3D reasoning
is genuinely unsolved even for a leading closed model.

**Finding 2: Capability is axis-dependent — no single model dominates.** In
aggregate the closed model leads (GPT-4o 55% > Qwen3-VL 45% > Qwen2-VL 40% at
baseline; no pairwise model gap reaches significance at N = 60, §7.6), but the
ranking *flips by axis*. Qwen3-VL-30B is the best 3D reasoner
(65%, driven by occlusion_resolution at 100% and ego_motion at 50%). GPT-4o leads on
distance_ordering (67%), traffic_light_transition (50%), and occlusion_resolution
(100%), yet is the *weakest* of the three on depth_ordering (29%). Conversely
Qwen2-VL-7B — the smallest, oldest model — is unexpectedly the strongest on
depth_ordering (86%). No single model dominates across the board; a scalar
leaderboard would hide these genuine capability trade-offs.

**Finding 3: Lane-occupancy reasoning is a shared failure for all three models.**
lane_occupancy sits at or near chance for every model (14% / 14% / 29%): egocentric
adjacent-lane assignment — a core driving competency — is unsolved regardless of
model scale or being closed-source. traffic_light_transition is similarly
near-chance for both open models (17% / 17%), though GPT-4o reaches 50% on it,
making it the one shared-weak axis that the closed model partially escapes.

**Finding 4: The failure is in grounded reasoning, not object recognition.** The
gpt-4o-mini judge finds faithfulness only *moderate* (0.46–0.71 across models and
prompts), and the qualitative transcripts in `error_analysis.md` show the models
usually *perceive* the right objects but *misjudge the relations among them*. In a
distance-ordering case (S018, gold B, Qwen2-VL predicts A) the model correctly
identifies a white van, a black car, and a white truck but assigns the wrong
near→far order. In an occlusion case (D012, gold D, predicted B) it correctly sees
the van and the silver car but reverses the depth relationship, claiming the
occluded vehicle is in front. In an event-ordering case (T004, gold D, predicted A)
it tracks the white van across frames but misreads its lateral motion as a lane
change. The same pattern appears for Qwen3-VL on distance_ordering (S016, S018),
where it correctly enumerates the vehicles before producing the wrong order.
Strikingly, Qwen3-VL-30B has the *lowest* faithfulness (0.46) yet the *highest*
consistency (0.94): its reasoning is fluent and internally coherent — the stated
chain supports the chosen answer — but is poorly grounded in the actual scene, the
worst combination for a safety-critical system. The bottleneck is grounded spatial
reasoning, not recognition.

**Finding 5 (headline): The grounded-prompt remedy is not universal — it helps the
open models but hurts the strong closed one.** Forcing explicit perceptual
enumeration before reasoning improves overall accuracy by **+10.0** points for
Qwen2-VL-7B (40.0% → 50.0%) and **+6.7** points for Qwen3-VL-30B (45.0% → 51.7%),
with the largest gains for the weaker model on its hardest slices (Qwen2-VL +17 on
hard, 28% → 45%; +22 on night, 39% → 61%). But the same prompt *hurts* GPT-4o:
overall accuracy drops **−10.9** points (55.0% → 44.1%), and it degrades across most
slices — single-frame 59% → 41%, urban 55% → 44%, easy 25% → 12%. The interpretation
is that explicit perceptual enumeration corrects errors that stem from *ungrounded,
language-prior reasoning* — exactly the open models' failure mode — but for a model
that is already well-grounded, the extra structure is distracting and
over-constraining, pulling it off correct answers it would otherwise reach. Notably,
grounding *does* raise judge-faithfulness for Qwen2-VL (0.56 → 0.71) and GPT-4o
(0.61 → 0.68) even where it does not help (or hurts) accuracy, so the prompt does
make the reasoning more grounded — it simply does not translate into more correct
answers for the strong model. Paired significance tests (§7.6) temper this picture: the
GPT-4o degradation is statistically robust (its 95% bootstrap CI on the drop excludes
zero), whereas the two open-model gains are directional trends that do not individually
reach significance at N = 60. The remedy is therefore best understood as a targeted
fix for weak, ungrounded reasoners, not a universal accuracy lever.

### 7.6 Statistical significance

All claims in this section are checked with paired, distribution-light tests computed
from the per-item predictions by `scripts/significance.py` — exact McNemar for paired
binary comparisons, a 10,000-resample percentile bootstrap for accuracy and
paired-difference 95% CIs, and an exact one-sided binomial test against the 25% chance
floor (full tables in `results/analysis/significance.md`). Two results are statistically
firm. First, **every model–prompt condition is significantly above chance** (p ≤ 0.0075,
all surviving a Bonferroni correction for the six tests), confirming the models genuinely
engage the benchmark even while remaining far from competent (Finding 1). Second, of the
three grounded-prompt effects (Finding 5) **only the GPT-4o degradation is individually
defensible**: its paired accuracy drop has a 95% bootstrap CI of [−21.7, −1.7] points that
excludes zero, with a borderline exact McNemar p = 0.065 (discordant 9/2). The two
open-model *gains* are directionally consistent but **not** individually significant at
N = 60 — Qwen2-VL +10.0 pt (McNemar p = 0.109, CI [0.0, +20.0]) and Qwen3-VL +6.7 pt
(p = 0.388, CI [−5.0, +18.3]) — and no per-axis remedy effect reaches significance
(all p ≥ 0.125). Third, **no pairwise model difference is significant** (at baseline,
GPT-4o vs Qwen3-VL p = 0.18, GPT-4o vs Qwen2-VL p = 0.16, Qwen3-VL vs Qwen2-VL p = 0.70):
the 40/45/55% aggregate ordering is within sampling noise, which *supports* the
"no single model dominates" reading (Finding 2) while cautioning against treating that
order as a real capability ranking. We therefore present the open-model remedy gains and
the cross-model ranking as **suggestive trends**, and the above-chance (but
far-from-competent) result and the GPT-4o degradation as **statistically supported**.
(Tests use a strict empty-prediction-is-incorrect convention with denominator 60, so
GPT-4o/grounded is 43.3% here versus the scored-only 44.1% in Table 2 and the drop is
−11.7 vs −10.9 pt; conclusions are identical under either convention.)

---

## 8. Limitations

Several limitations qualify our conclusions. **Sample size:** AD-VQA60 has 60
items with only 6–7 per subcategory, so per-subcategory and per-slice numbers
(Tables 3–4) are indicative, not statistically tight, and dramatic cell values
(e.g., 0% vs 100% on occlusion) reflect a handful of items. Formal paired tests (§7.6)
bear this out: only the above-chance result and the GPT-4o remedy degradation reach
significance, while the open-model remedy gains and every cross-model difference do not. **Sensor scope:** we
use CAM_FRONT only, ignoring the surround-view and LiDAR signals available in
nuScenes that a deployed system would use. **LLM-judge metrics:** faithfulness and
consistency are scored by a *small* judge (gpt-4o-mini) rather than a human or a
large frontier judge, so these two metrics should be read as moderate-fidelity
proxies; only accuracy and hallucination are exact. **Verifier is itself a VLM:**
the visual verification pass (answerability, visible elements, traffic-light state)
relies on a vision model, so the 6 traffic-light gold labels and the faithfulness
reference lists inherit that model's error.

---

## 9. Conclusion & Future Work

We presented **AD-VQA60**, a 60-item driving QA benchmark whose gold answers are
derived from nuScenes 3D ground truth and verified against the real frames, and
showed that this grounded construction is not a formality: an ungrounded draft had
41% of its hallucination probes contradicting ground truth, which the rebuild
eliminated entirely. On the clean benchmark, three VLMs — two open and one leading
closed model — all remain far from competent (40–55% baseline vs 25% chance).
Capability is axis-dependent rather than monotone in scale or recency: GPT-4o leads
in aggregate but the per-axis ranking flips (Qwen3-VL best at 3D, Qwen2-VL best at
depth ordering, GPT-4o best at distance ordering and traffic lights), so a scalar
leaderboard hides real trade-offs. Lane-occupancy reasoning fails at or near chance
for all three, and the dominant failure mode is misjudged spatial relations rather
than missed objects — with Qwen3-VL exhibiting fluent, self-consistent reasoning
that is nonetheless poorly grounded (lowest faithfulness, highest consistency). Our
headline result is that the grounded-prompt remedy is *not universal*: it helps the
two open models (+10.0 / +6.7), largest on the weaker model's hard and night slices,
but hurts the already-grounded GPT-4o (−10.9), so explicit perceptual enumeration is
a targeted fix for ungrounded reasoners rather than a general-purpose accuracy lever.

Future work includes: adding more model families and decoding settings; replacing
the small gpt-4o-mini faithfulness/consistency judge with a human or large frontier
judge; scaling AD-VQA60 well beyond 60 items (and beyond 6–7 per subcategory) to
obtain tight per-subcategory confidence intervals; incorporating surround-view and
LiDAR signals; and extending the grounded-prompt remedy into a structured two-stage
perceive-then-reason pipeline with an external detector to remove the VLM-verifier
dependency.

---

## References

- H. Caesar, V. Bankiti, A. H. Lang, et al. *nuScenes: A Multimodal Dataset for
  Autonomous Driving.* CVPR, 2020.
- A. Kamath, J. Hessel, K.-W. Chang. *What's "up" with vision-language models?
  Investigating their struggle with spatial reasoning.* EMNLP, 2023.
- Y. Li, Y. Du, K. Zhou, et al. *Evaluating Object Hallucination in Large
  Vision-Language Models (POPE).* EMNLP, 2023.
- S. Tong, Z. Liu, Y. Zhai, et al. *Eyes Wide Shut? Exploring the Visual
  Shortcomings of Multimodal LLMs.* CVPR, 2024.
- P. Wang, S. Bai, S. Tan, et al. *Qwen2-VL: Enhancing Vision-Language Model's
  Perception of the World at Any Resolution.* 2024.
- S. Xie, L. Kong, et al. *DriveBench: Are VLMs Ready for Autonomous Driving?
  An Empirical Study from the Reliability, Data, and Metric Perspectives.* ICCV, 2025.

---

## Appendix A: Reproducibility and Implementation

The benchmark and evaluation are produced by a deterministic script pipeline; this
appendix maps each stage to its script and records the exact thresholds so the results
can be regenerated (a condensed version of the developer notes in `METHODOLOGY_NOTES.md`).

| Stage | Script | Output |
|---|---|---|
| Image setup (symlink CAM_FRONT keyframes) | `setup_nuscenes.py` | `data/images/nuscenes/<scene>/CAM_FRONT/frame_NNNN.jpg` |
| Ground-truth extraction (per-frame ego-frame records) | `nuscenes_grounding.py` | `data/grounding/scene_annotations*.json` |
| GT-derived question generation | `build_specs.py` | `data/grounding/item_specs.json` |
| Visual verification (60 per-item vision agents) | agent workflow | answerability, `visible_elements`, traffic-light state |
| Assembly | `assemble_dataset.py` | `data/dataset.json` |
| Validation | `validate_dataset.py` | balance / provenance / 0-contradiction checks |
| Evaluation (3 models x 2 prompts) | `run_evaluation.py` | `results/<model>/<prompt>/raw_results.json` |
| Offline metric recompute | `recompute_metrics.py` | `metrics_summary.json`, `per_entry_metrics.json` |
| Figures and tables | `analyze_results.py` | `results/analysis/*.png`, `results_table.tex` |
| Significance tests | `significance.py` | `results/analysis/significance.{json,md}` |

**Decision thresholds.** relative_position uses the sign of the nearest vehicle's
projected image x-position; lane_occupancy uses lateral-offset bands |y| ∈ [1.8, 5.6] m
restricted to close, clearly visible vehicles; depth/distance ordering uses Euclidean
range with referents required visible (close, non-tiny 2D box); occlusion_resolution
fires when a far, low-visibility vehicle's 2D box is >60% contained behind a closer,
larger one; ego_motion maps ego speed/yaw-rate bands to stationary / straight / braking /
turning; event_ordering and action_prediction track the lead vehicle (nearest, prominent)
across three keyframes ~1 s apart. Options are shuffled to an exact 15/15/15/15 A/B/C/D
gold balance; night items are promoted to *hard*.

**Validation result.** 60 items, 20/20/20 across axes (subcategories 7/7/6),
18 night / 42 urban, gold A/B/C/D = 17/15/15/13, all images present, `visual_elements`
on every item, and 0 POPE/ground-truth contradictions (versus 55 of 135 in the ungrounded
draft). Gold provenance: 54 items from nuScenes 3D ground truth, 6 traffic-lights read
from frames.

**Hardware and cost.** The two open models run locally on a single RTX PRO 6000 (Blackwell)
with greedy decoding; the Qwen3-VL MoE requires the "eager" experts kernel because the
optimized grouped-matmul kernel needs CUDA compute capability 9.0. GPT-4o is queried via
the OpenAI API (`gpt-4o`) at temperature 0 with high image detail; the full API run cost
approximately \$1.90.

---

## Appendix B: Statistical Significance Tables

Full output of `significance.py` (10,000 bootstrap resamples, seed 12345; exact McNemar;
exact one-sided binomial against the 25% chance floor; strict convention where an
unparseable answer counts as incorrect, denominator 60). Summarized in Section 7.6.

**B.1 — Accuracy vs. chance (25%).**

| Model | Prompt | Acc | 95% CI | p vs chance |
|---|---|---|---|---|
| Qwen2-VL-7B | baseline | 40.0% | [28.3, 53.3] | 0.0075 |
| Qwen2-VL-7B | grounded | 50.0% | [38.3, 63.3] | <0.001 |
| Qwen3-VL-30B | baseline | 45.0% | [31.7, 58.3] | <0.001 |
| Qwen3-VL-30B | grounded | 51.7% | [38.3, 65.0] | <0.001 |
| GPT-4o | baseline | 55.0% | [41.7, 66.7] | <0.001 |
| GPT-4o | grounded | 43.3% | [31.7, 55.0] | 0.0015 |

**B.2 — Grounded-prompt remedy (paired, baseline → grounded).**

| Model | Δ | 95% CI on Δ | McNemar b/c | p |
|---|---|---|---|---|
| Qwen2-VL-7B | +10.0 pt | [0.0, +20.0] | 2/8 | 0.109 |
| Qwen3-VL-30B | +6.7 pt | [−5.0, +18.3] | 4/8 | 0.388 |
| GPT-4o | −11.7 pt | [−21.7, −1.7] | 9/2 | 0.065 |

**B.3 — Pairwise model comparison (exact McNemar, paired by item).**

| Prompt | Comparison | p |
|---|---|---|
| baseline | Qwen2-VL vs Qwen3-VL | 0.701 |
| baseline | Qwen2-VL vs GPT-4o | 0.163 |
| baseline | Qwen3-VL vs GPT-4o | 0.180 |
| grounded | Qwen2-VL vs Qwen3-VL | 1.000 |
| grounded | Qwen2-VL vs GPT-4o | 0.585 |
| grounded | Qwen3-VL vs GPT-4o | 0.302 |

No pairwise model difference reaches significance at N = 60.
