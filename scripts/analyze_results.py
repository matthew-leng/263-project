#!/usr/bin/env python3
"""
Generate figures and tables for the paper from evaluation results.

Usage:
    python scripts/analyze_results.py
    python scripts/analyze_results.py --output-dir results/analysis

Produces:
    results/analysis/
        accuracy_by_category.png
        accuracy_by_difficulty.png
        accuracy_by_scene_type.png
        hallucination_by_category.png
        metrics_heatmap.png
        results_table.csv
        results_table.tex   (LaTeX table for the paper)
        comparison_summary.json
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).parent.parent))

RESULTS_ROOT = Path("results")
OUTPUT_DIR = Path("results/analysis")
MODELS = {
    "gpt4o": "GPT-4o",
    "Qwen_Qwen2-VL-7B-Instruct": "Qwen2-VL-7B",
}
COLORS = ["#2196F3", "#FF5722"]


def load_summaries() -> dict:
    """Load metrics_summary.json for all available models."""
    summaries = {}
    for model_dir in RESULTS_ROOT.iterdir():
        if not model_dir.is_dir() or model_dir.name == "analysis":
            continue
        summary_path = model_dir / "metrics_summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                summaries[model_dir.name] = json.load(f)
    return summaries


def load_per_entry(model_dir_name: str) -> dict:
    path = RESULTS_ROOT / model_dir_name / "per_entry_metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def model_label(dir_name: str) -> str:
    return MODELS.get(dir_name, dir_name)


def plot_accuracy_by_category(summaries: dict, output_dir: Path):
    categories = ["spatial", "temporal", "3d"]
    labels = ["Spatial", "Temporal", "3D"]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(categories))
    width = 0.35

    for i, (model_dir, summary) in enumerate(summaries.items()):
        by_cat = summary["metrics"]["accuracy"]["by_category"]
        vals = [by_cat.get(c, {}).get("accuracy") or 0 for c in categories]
        bars = ax.bar(x + i * width - width / 2, vals, width, label=model_label(model_dir),
                      color=COLORS[i % len(COLORS)], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.0%}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Accuracy")
    ax.set_title("MCQ Accuracy by Category")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_by_category.png", dpi=150)
    plt.close(fig)
    print("  accuracy_by_category.png")


def plot_accuracy_by_difficulty(summaries: dict, output_dir: Path):
    difficulties = ["easy", "medium", "hard"]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(difficulties))
    width = 0.35

    for i, (model_dir, summary) in enumerate(summaries.items()):
        by_diff = summary["metrics"]["accuracy"]["by_difficulty"]
        vals = [by_diff.get(d, {}).get("accuracy") or 0 for d in difficulties]
        bars = ax.bar(x + i * width - width / 2, vals, width, label=model_label(model_dir),
                      color=COLORS[i % len(COLORS)], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.0%}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Accuracy")
    ax.set_title("MCQ Accuracy by Difficulty")
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in difficulties])
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_by_difficulty.png", dpi=150)
    plt.close(fig)
    print("  accuracy_by_difficulty.png")


def plot_accuracy_by_scene(summaries: dict, output_dir: Path):
    scenes = ["urban", "highway", "night"]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(scenes))
    width = 0.35

    for i, (model_dir, summary) in enumerate(summaries.items()):
        by_scene = summary["metrics"]["accuracy"]["by_scene_type"]
        vals = [by_scene.get(s, {}).get("accuracy") or 0 for s in scenes]
        bars = ax.bar(x + i * width - width / 2, vals, width, label=model_label(model_dir),
                      color=COLORS[i % len(COLORS)], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.0%}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Accuracy")
    ax.set_title("MCQ Accuracy by Scene Type")
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in scenes])
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_by_scene_type.png", dpi=150)
    plt.close(fig)
    print("  accuracy_by_scene_type.png")


def plot_hallucination(summaries: dict, output_dir: Path):
    categories = ["spatial", "temporal", "3d"]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(categories))
    width = 0.35

    for i, (model_dir, summary) in enumerate(summaries.items()):
        by_cat = summary["metrics"]["hallucination"]["per_category"]
        vals = [by_cat.get(c, {}).get("hallucination_rate") or 0 for c in categories]
        bars = ax.bar(x + i * width - width / 2, vals, width, label=model_label(model_dir),
                      color=COLORS[i % len(COLORS)], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.0%}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Hallucination Rate")
    ax.set_title("POPE Hallucination Rate by Category\n(higher = worse)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Spatial", "Temporal", "3D"])
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "hallucination_by_category.png", dpi=150)
    plt.close(fig)
    print("  hallucination_by_category.png")


def plot_metrics_heatmap(summaries: dict, output_dir: Path):
    """Summary heatmap: all 4 metrics × all categories per model."""
    if not summaries:
        return

    rows = []
    for model_dir, summary in summaries.items():
        m = summary["metrics"]
        for cat in ["spatial", "temporal", "3d"]:
            row = {
                "Model": model_label(model_dir),
                "Category": cat.capitalize(),
                "Accuracy": m["accuracy"]["by_category"].get(cat, {}).get("accuracy"),
                "Faithfulness": m["faithfulness"]["per_category"].get(cat),
                "Hallucination": m["hallucination"]["per_category"].get(cat, {}).get("hallucination_rate"),
                "Consistency": m["consistency"]["per_category"].get(cat),
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    df = df.set_index(["Model", "Category"])

    fig, axes = plt.subplots(1, len(summaries), figsize=(6 * len(summaries), 4), squeeze=False)
    metric_cols = ["Accuracy", "Faithfulness", "Hallucination", "Consistency"]

    for ax_idx, (model_dir, summary) in enumerate(summaries.items()):
        label = model_label(model_dir)
        sub = df.xs(label, level="Model")[metric_cols] if label in df.index.get_level_values("Model") else None
        if sub is None or sub.empty:
            continue
        ax = axes[0][ax_idx]
        im = ax.imshow(sub.values.astype(float), vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(metric_cols)))
        ax.set_xticklabels(metric_cols, rotation=30, ha="right", fontsize=9)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub.index, fontsize=9)
        ax.set_title(label)
        for r in range(len(sub)):
            for c in range(len(metric_cols)):
                val = sub.values[r, c]
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8,
                            color="black")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Metrics by Category per Model", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  metrics_heatmap.png")


def build_table(summaries: dict) -> pd.DataFrame:
    rows = []
    for model_dir, summary in summaries.items():
        m = summary["metrics"]
        row = {
            "Model": model_label(model_dir),
            "Overall Acc.": m["accuracy"]["overall"].get("accuracy"),
            "Spatial Acc.": m["accuracy"]["by_category"].get("spatial", {}).get("accuracy"),
            "Temporal Acc.": m["accuracy"]["by_category"].get("temporal", {}).get("accuracy"),
            "3D Acc.": m["accuracy"]["by_category"].get("3d", {}).get("accuracy"),
            "Faithfulness": m["faithfulness"].get("mean_faithfulness"),
            "Halluc. Rate": m["hallucination"].get("hallucination_rate"),
            "Consistency": m["consistency"].get("mean_consistency"),
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


def to_latex(df: pd.DataFrame) -> str:
    pct_cols = ["Overall Acc.", "Spatial Acc.", "Temporal Acc.", "3D Acc.", "Halluc. Rate"]
    df_fmt = df.copy()
    for col in pct_cols:
        df_fmt[col] = df_fmt[col].apply(lambda x: f"{x:.1%}" if x is not None else "-")
    for col in ["Faithfulness", "Consistency"]:
        df_fmt[col] = df_fmt[col].apply(lambda x: f"{x:.3f}" if x is not None else "-")
    return df_fmt.to_latex(bold_rows=True, caption="VLM evaluation results on AD-VQA60 benchmark.",
                           label="tab:results", escape=False)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/analysis")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_summaries()
    if not summaries:
        print("No results found in results/. Run scripts/run_evaluation.py first.")
        return 1

    print(f"Found results for: {list(summaries.keys())}")
    print(f"Saving plots to {output_dir}/\n")

    plot_accuracy_by_category(summaries, output_dir)
    plot_accuracy_by_difficulty(summaries, output_dir)
    plot_accuracy_by_scene(summaries, output_dir)
    plot_hallucination(summaries, output_dir)
    plot_metrics_heatmap(summaries, output_dir)

    # CSV + LaTeX table
    df = build_table(summaries)
    df.to_csv(output_dir / "results_table.csv")
    print("  results_table.csv")

    latex = to_latex(df)
    (output_dir / "results_table.tex").write_text(latex)
    print("  results_table.tex")

    # Comparison JSON
    comparison = {
        model_label(k): {
            "overall_accuracy": v["metrics"]["accuracy"]["overall"].get("accuracy"),
            "faithfulness": v["metrics"]["faithfulness"].get("mean_faithfulness"),
            "hallucination_rate": v["metrics"]["hallucination"].get("hallucination_rate"),
            "consistency": v["metrics"]["consistency"].get("mean_consistency"),
        }
        for k, v in summaries.items()
    }
    (output_dir / "comparison_summary.json").write_text(json.dumps(comparison, indent=2))
    print("  comparison_summary.json")

    print("\nSummary Table:")
    print(df.to_string(float_format=lambda x: f"{x:.3f}" if x else "-"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
