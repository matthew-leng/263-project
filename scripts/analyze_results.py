#!/usr/bin/env python3
"""
Generate figures and tables for the paper from evaluation results.

Scans results/<model>/<prompt_mode>/metrics_summary.json (+ per_entry_metrics.json)
and produces, in results/analysis/:
    accuracy_by_category.png        (baseline, all models)
    accuracy_by_subcategory.png
    accuracy_by_scene_type.png
    accuracy_by_difficulty.png
    accuracy_by_input_type.png
    hallucination_by_category.png
    metrics_heatmap.png
    remedy_baseline_vs_grounded.png (the grounded-prompt remedy effect, per model)
    results_table.csv / results_table.tex / comparison_summary.json

Usage: python scripts/analyze_results.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

RESULTS_ROOT = Path("results")
OUTPUT_DIR = Path("results/analysis")

LABELS = {
    "gpt-4o": "GPT-4o",
    "Qwen_Qwen2-VL-7B-Instruct": "Qwen2-VL-7B",
    "Qwen_Qwen3-VL-30B-A3B-Instruct": "Qwen3-VL-30B-A3B",
}
COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
CATS = ["spatial", "temporal", "3d"]
CAT_LABELS = ["Spatial", "Temporal", "3D"]


def label(model_dir):
    return LABELS.get(model_dir, model_dir)


def load_all():
    """Return {(model_dir, variant): summary}."""
    out = {}
    if not RESULTS_ROOT.exists():
        return out
    for model_dir in sorted(RESULTS_ROOT.iterdir()):
        if not model_dir.is_dir() or model_dir.name == "analysis":
            continue
        for variant_dir in sorted(model_dir.iterdir()):
            sp = variant_dir / "metrics_summary.json"
            if sp.exists():
                out[(model_dir.name, variant_dir.name)] = json.load(open(sp))
    return out


def _grouped_bar(ax, models, keys, key_labels, value_fn, title, ylabel, pct=True):
    x = np.arange(len(keys))
    n = max(1, len(models))
    width = 0.8 / n
    for i, (m, summary) in enumerate(models):
        vals = [value_fn(summary, k) or 0 for k in keys]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width,
                      label=label(m), color=COLORS[i % len(COLORS)], alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{v:.0%}" if pct else f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(key_labels)
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.set_ylim(0, 1.12); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    if pct:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))


def baseline_models(summaries):
    return [(m, s) for (m, v), s in summaries.items() if v == "baseline"]


def acc_by(summary, group):
    return lambda key: (summary["metrics"]["accuracy"][group].get(key, {}) or {}).get("accuracy")


def fig(name, plotter, *args):
    figsize = args[-1] if args and isinstance(args[-1], tuple) else (7.5, 4.2)
    f, ax = plt.subplots(figsize=figsize)
    plotter(ax)
    f.tight_layout(); f.savefig(OUTPUT_DIR / name, dpi=150, bbox_inches="tight"); plt.close(f)
    print("  " + name)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = load_all()
    if not summaries:
        print("No results found in results/. Run scripts/run_evaluation.py first.")
        return 1
    print("Found:", {f"{m}/{v}" for (m, v) in summaries})
    base = baseline_models(summaries)

    # --- baseline accuracy breakdowns ---
    if base:
        fig("accuracy_by_category.png", lambda ax: _grouped_bar(
            ax, base, CATS, CAT_LABELS, lambda s, k: acc_by(s, "by_category")(k),
            "MCQ Accuracy by Category (baseline prompt)", "Accuracy"))

        subs = ["relative_position", "lane_occupancy", "distance_ordering",
                "event_ordering", "action_prediction", "traffic_light_transition",
                "depth_ordering", "occlusion_resolution", "ego_motion"]
        sub_lbl = ["rel_pos", "lane", "dist", "event", "action", "t_light", "depth", "occl", "ego"]
        fig("accuracy_by_subcategory.png", lambda ax: _grouped_bar(
            ax, base, subs, sub_lbl, lambda s, k: acc_by(s, "by_subcategory")(k),
            "Accuracy by Subcategory (baseline)", "Accuracy"), (11, 4.2))

        fig("accuracy_by_scene_type.png", lambda ax: _grouped_bar(
            ax, base, ["urban", "night"], ["Urban (day)", "Night"],
            lambda s, k: acc_by(s, "by_scene_type")(k),
            "Accuracy by Scene Type (baseline)", "Accuracy"))

        fig("accuracy_by_difficulty.png", lambda ax: _grouped_bar(
            ax, base, ["easy", "medium", "hard"], ["Easy", "Medium", "Hard"],
            lambda s, k: acc_by(s, "by_difficulty")(k),
            "Accuracy by Difficulty (baseline)", "Accuracy"))

        fig("accuracy_by_input_type.png", lambda ax: _grouped_bar(
            ax, base, ["single", "multi"], ["Single-frame", "Multi-frame"],
            lambda s, k: acc_by(s, "by_input_type")(k),
            "Accuracy by Input Type (baseline)", "Accuracy"))

        def halluc(s, k):
            return (s["metrics"]["hallucination"]["per_category"].get(k, {}) or {}).get("hallucination_rate")
        fig("hallucination_by_category.png", lambda ax: _grouped_bar(
            ax, base, CATS, CAT_LABELS, halluc,
            "POPE Hallucination Rate by Category (higher = worse)", "Hallucination rate"))

    # --- remedy: baseline vs grounded, per model, overall + by category ---
    models = sorted({m for (m, v) in summaries})
    have_grounded = any(v == "grounded" for (m, v) in summaries)
    if have_grounded:
        def remedy_plot(ax):
            groups = ["Overall"] + CAT_LABELS
            x = np.arange(len(groups)); n = len(models); width = 0.8 / max(1, n)
            for i, m in enumerate(models):
                b = summaries.get((m, "baseline")); g = summaries.get((m, "grounded"))
                if not b or not g:
                    continue
                def ga(s, cat):
                    if cat == "Overall":
                        return s["metrics"]["accuracy"]["overall"]["accuracy"] or 0
                    return acc_by(s, "by_category")(cat.lower() if cat != "3D" else "3d") or 0
                bv = [ga(b, c) for c in groups]; gv = [ga(g, c) for c in groups]
                xc = x + i * width - 0.4 + width / 2
                ax.bar(xc, bv, width=width, color=COLORS[i % len(COLORS)], alpha=0.4,
                       label=f"{label(m)} baseline")
                ax.bar(xc, gv, width=width * 0.5, color=COLORS[i % len(COLORS)], alpha=0.95,
                       label=f"{label(m)} grounded")
                for xi, (bb, gg) in zip(xc, zip(bv, gv)):
                    ax.annotate("", xy=(xi, gg), xytext=(xi, bb),
                                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
            ax.set_xticks(x); ax.set_xticklabels(groups)
            ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.12)
            ax.set_title("Grounded-prompt remedy: baseline → grounded")
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
            ax.legend(fontsize=8, ncol=2); ax.grid(axis="y", alpha=0.3)
        fig("remedy_baseline_vs_grounded.png", remedy_plot, (9, 4.6))

    # --- metrics heatmap (baseline) ---
    if base:
        def heatmap(ax_unused):
            pass
        rows = []
        for m, s in base:
            mm = s["metrics"]
            for cat in CATS:
                rows.append({
                    "Model": label(m), "Category": cat.capitalize(),
                    "Accuracy": acc_by(s, "by_category")(cat),
                    "Faithful": mm["faithfulness"]["per_category"].get(cat),
                    "¬Halluc.": (1 - mm["hallucination"]["per_category"].get(cat, {}).get("hallucination_rate")
                                 if mm["hallucination"]["per_category"].get(cat, {}).get("hallucination_rate") is not None else None),
                    "Consist.": mm["consistency"]["per_category"].get(cat),
                })
        df = pd.DataFrame(rows)
        mcols = ["Accuracy", "Faithful", "¬Halluc.", "Consist."]
        f, axes = plt.subplots(1, len(base), figsize=(4.2 * len(base), 4), squeeze=False)
        for ai, (m, s) in enumerate(base):
            sub = df[df.Model == label(m)].set_index("Category")[mcols]
            ax = axes[0][ai]
            im = ax.imshow(sub.values.astype(float), vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
            ax.set_xticks(range(len(mcols))); ax.set_xticklabels(mcols, rotation=30, ha="right", fontsize=9)
            ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub.index, fontsize=9)
            ax.set_title(label(m))
            for r in range(len(sub)):
                for c in range(len(mcols)):
                    val = sub.values[r, c]
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        f.suptitle("Per-category metrics (baseline; higher=better, ¬Halluc.=1−rate)", y=1.03)
        f.tight_layout(); f.savefig(OUTPUT_DIR / "metrics_heatmap.png", dpi=150, bbox_inches="tight"); plt.close(f)
        print("  metrics_heatmap.png")

    # --- results table (all model×variant) ---
    rows = []
    for (m, v), s in sorted(summaries.items()):
        mm = s["metrics"]
        rows.append({
            "Model": label(m), "Prompt": v,
            "Overall": mm["accuracy"]["overall"]["accuracy"],
            "Spatial": acc_by(s, "by_category")("spatial"),
            "Temporal": acc_by(s, "by_category")("temporal"),
            "3D": acc_by(s, "by_category")("3d"),
            "Faithful": mm["faithfulness"].get("mean_faithfulness"),
            "Halluc.": mm["hallucination"].get("hallucination_rate"),
            "Consist.": mm["consistency"].get("mean_consistency"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "results_table.csv", index=False)
    print("  results_table.csv")

    def fmt(df):
        d = df.copy()
        for c in ["Overall", "Spatial", "Temporal", "3D", "Halluc."]:
            d[c] = d[c].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "-")
        for c in ["Faithful", "Consist."]:
            d[c] = d[c].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "-")
        return d
    (OUTPUT_DIR / "results_table.tex").write_text(
        fmt(df).to_latex(index=False, escape=False,
                         caption="VLM results on AD-VQA60 (60 grounded items).", label="tab:results"))
    print("  results_table.tex")
    (OUTPUT_DIR / "comparison_summary.json").write_text(json.dumps(rows, indent=2))
    print("  comparison_summary.json")

    print("\n" + fmt(df).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
