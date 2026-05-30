#!/usr/bin/env python3
"""Error analysis for the report: per-subcategory / scene-type / input-type accuracy,
the grounded-remedy delta, and qualitative failure transcripts. Writes
results/analysis/error_analysis.md (and .json)."""
import json
from collections import defaultdict
from pathlib import Path

R = Path("results")
OUT = Path("results/analysis")
MODELS = {"Qwen_Qwen2-VL-7B-Instruct": "Qwen2-VL-7B", "Qwen_Qwen3-VL-30B-A3B-Instruct": "Qwen3-VL-30B-A3B",
          "gpt-4o": "GPT-4o"}


def load(model, variant):
    p = R / model / variant / "raw_results.json"
    return json.load(open(p)) if p.exists() else []


def acc(rows):
    v = [r for r in rows if not r.get("error") and r.get("predicted_answer")]
    return (sum(r["predicted_answer"] == r["gold_answer"] for r in v) / len(v), len(v)) if v else (None, 0)


def by(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r.get(key)].append(r)
    return {k: acc(v) for k, v in g.items()}


lines = ["# AD-VQA60 — error analysis\n"]
data = {}
for model, mlabel in MODELS.items():
    for variant in ["baseline", "grounded"]:
        rows = load(model, variant)
        if not rows:
            continue
        data[f"{mlabel}/{variant}"] = {
            "overall": acc(rows),
            "by_subcategory": by(rows, "subcategory"),
            "by_scene_type": by(rows, "scene_type"),
            "by_input_type": by(rows, "input_type"),
            "by_difficulty": by(rows, "difficulty"),
        }

# subcategory table (baseline)
subs = ["relative_position", "lane_occupancy", "distance_ordering", "event_ordering",
        "action_prediction", "traffic_light_transition", "depth_ordering", "occlusion_resolution", "ego_motion"]
lines.append("## Baseline accuracy by subcategory\n")
lines.append("| subcategory | " + " | ".join(MODELS.values()) + " |")
lines.append("|---|" + "---|" * len(MODELS))
for s in subs:
    cells = []
    for mlabel in MODELS.values():
        a = data.get(f"{mlabel}/baseline", {}).get("by_subcategory", {}).get(s, (None, 0))[0]
        cells.append(f"{a:.0%}" if a is not None else "-")
    lines.append(f"| {s} | " + " | ".join(cells) + " |")

# scene / input / difficulty + remedy delta
lines.append("\n## Slices and grounded-remedy delta\n")
for key in ["by_scene_type", "by_input_type", "by_difficulty"]:
    lines.append(f"\n### {key}\n")
    for tag in sorted({k for d in data.values() for k in d[key]}):
        row = [f"**{tag}**"]
        for mlabel in MODELS.values():
            b = data.get(f"{mlabel}/baseline", {}).get(key, {}).get(tag, (None, 0))[0]
            g = data.get(f"{mlabel}/grounded", {}).get(key, {}).get(tag, (None, 0))[0]
            row.append(f"{mlabel}: {b:.0%}→{g:.0%}" if b is not None and g is not None else "-")
        lines.append("- " + "; ".join(row))

# qualitative failures: shared wrong items, with reasoning
lines.append("\n## Qualitative failure cases (baseline)\n")
ds = {e["id"]: e for e in json.load(open("data/dataset.json"))["entries"]}
picks = []
for model, mlabel in MODELS.items():
    rows = {r["id"]: r for r in load(model, "baseline")}
    for eid in ["S016", "S018", "T009", "D012", "T004"]:
        r = rows.get(eid)
        if r and r.get("predicted_answer") and r["predicted_answer"] != r["gold_answer"] and not any(p[0] == eid and p[1] == mlabel for p in [(x['id'], x['model']) for x in picks]):
            picks.append({"id": eid, "model": mlabel, "subcat": r["subcategory"],
                          "q": ds[eid]["question"], "options": ds[eid]["options"],
                          "gold": r["gold_answer"], "pred": r["predicted_answer"],
                          "reasoning": (r.get("reasoning") or "")[:500]})
for p in picks[:6]:
    lines.append(f"\n**[{p['id']}] {p['subcat']} — {p['model']}** (gold {p['gold']}, predicted {p['pred']})")
    lines.append(f"> Q: {p['q']}")
    lines.append(f"> Reasoning: {p['reasoning']}")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "error_analysis.json").write_text(json.dumps(data, indent=2, default=str))
(OUT / "error_analysis.md").write_text("\n".join(lines))
print("\n".join(lines))
print("\nWrote", OUT / "error_analysis.md")
