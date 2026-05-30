#!/usr/bin/env python3
"""
Statistical significance analysis for AD-VQA60 results.

Reads the committed per-item predictions in
results/<model>/<prompt>/raw_results.json and computes, with NO model re-runs:

  1. Accuracy vs chance (per model x prompt): accuracy, a 95% bootstrap CI, and an
     exact one-sided binomial test against the 25% chance floor.
  2. Grounded-prompt remedy (per model): the baseline->grounded accuracy delta, a
     paired bootstrap 95% CI on that delta, and an exact McNemar test, overall and
     per reasoning axis.
  3. Pairwise model comparison (per prompt): an exact McNemar test for each model
     pair (are the GPT-4o > Qwen3 > Qwen2 gaps real at N = 60?).

Convention: an item is correct iff predicted_answer == gold_answer; an unparseable
/ empty prediction counts as incorrect (strict), and the denominator is all
non-error items (60). This makes every condition fully paired by item id. The one
unparseable item (GPT-4o/grounded, T019) makes that cell 26/60 = 43.3% here vs the
report's scored-only 26/59 = 44.1%; significance conclusions are unaffected.

Pure standard library (random, math, json) -- no numpy/scipy required.

Usage:
    python scripts/significance.py
    python scripts/significance.py --bootstrap 20000 --seed 0
Outputs:
    results/analysis/significance.json
    results/analysis/significance.md
"""
import argparse
import json
import math
import random
from pathlib import Path

RESULTS_ROOT = Path("results")
OUTPUT_DIR = Path("results/analysis")
CHANCE = 0.25
AXES = ["spatial", "temporal", "3d"]

# Display labels + the order/identity we want in the tables.
LABELS = {
    "Qwen_Qwen2-VL-7B-Instruct": "Qwen2-VL-7B",
    "Qwen_Qwen3-VL-30B-A3B-Instruct": "Qwen3-VL-30B",
    "gpt-4o": "GPT-4o",
}
MODEL_ORDER = ["Qwen_Qwen2-VL-7B-Instruct", "Qwen_Qwen3-VL-30B-A3B-Instruct", "gpt-4o"]


# --------------------------------------------------------------------------- IO
def load_condition(model_dir: str, prompt: str) -> dict:
    """Return {item_id: {"correct": bool, "category": str}} for one condition."""
    path = RESULTS_ROOT / model_dir / prompt / "raw_results.json"
    if not path.exists():
        return {}
    rows = json.load(open(path))
    out = {}
    for r in rows:
        if r.get("error"):
            # A hard error (e.g. images missing) -- treat as incorrect, keep paired.
            correct = False
        else:
            pred = (r.get("predicted_answer") or "").strip()
            correct = bool(pred) and pred == r.get("gold_answer")
        out[r["id"]] = {"correct": correct, "category": r.get("category", "?")}
    return out


# ------------------------------------------------------------------- statistics
def bootstrap_ci(flags, B, rng, alpha=0.05):
    """Percentile bootstrap CI for the mean of a 0/1 list."""
    n = len(flags)
    if n == 0:
        return (None, None)
    means = []
    for _ in range(B):
        s = 0
        for _ in range(n):
            s += flags[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[max(0, int(math.floor((alpha / 2) * B)))]
    hi = means[min(B - 1, int(math.ceil((1 - alpha / 2) * B)) - 1)]
    return (lo, hi)


def paired_delta_ci(base_flags, grnd_flags, B, rng, alpha=0.05):
    """Percentile bootstrap CI for (acc_grounded - acc_baseline), paired by index."""
    n = len(base_flags)
    if n == 0:
        return (None, None)
    deltas = []
    for _ in range(B):
        sb = sg = 0
        for _ in range(n):
            i = rng.randrange(n)
            sb += base_flags[i]
            sg += grnd_flags[i]
        deltas.append((sg - sb) / n)
    deltas.sort()
    lo = deltas[max(0, int(math.floor((alpha / 2) * B)))]
    hi = deltas[min(B - 1, int(math.ceil((1 - alpha / 2) * B)) - 1)]
    return (lo, hi)


def binom_ge(k, n, p):
    """Exact one-sided P(X >= k) under Binomial(n, p)."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def discordant(base, grnd, ids):
    """b = base-correct & grounded-wrong; c = base-wrong & grounded-correct."""
    b = sum(1 for i in ids if base[i]["correct"] and not grnd[i]["correct"])
    c = sum(1 for i in ids if not base[i]["correct"] and grnd[i]["correct"])
    return b, c


def fmt_pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=10000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    B = args.bootstrap

    present = [m for m in MODEL_ORDER if (RESULTS_ROOT / m).is_dir()]
    data = {m: {p: load_condition(m, p) for p in ("baseline", "grounded")} for m in present}

    report = {
        "config": {"bootstrap": B, "seed": args.seed, "alpha": args.alpha,
                   "chance": CHANCE, "correctness": "strict (empty prediction = incorrect, denom = 60)"},
        "accuracy_vs_chance": [],
        "remedy": [],
        "model_pairwise": [],
    }

    # 1. Accuracy vs chance ---------------------------------------------------
    for m in present:
        for p in ("baseline", "grounded"):
            cond = data[m][p]
            if not cond:
                continue
            flags = [int(v["correct"]) for v in cond.values()]
            n = len(flags)
            k = sum(flags)
            acc = k / n
            lo, hi = bootstrap_ci(flags, B, rng, args.alpha)
            pval = binom_ge(k, n, CHANCE)
            report["accuracy_vs_chance"].append({
                "model": LABELS[m], "prompt": p, "n": n, "correct": k,
                "accuracy": acc, "ci95": [lo, hi],
                "p_vs_chance": pval, "sig": stars(pval),
            })

    # 2. Grounded remedy (paired) --------------------------------------------
    for m in present:
        base, grnd = data[m]["baseline"], data[m]["grounded"]
        if not base or not grnd:
            continue
        ids = sorted(set(base) & set(grnd))
        bf = [int(base[i]["correct"]) for i in ids]
        gf = [int(grnd[i]["correct"]) for i in ids]
        d_overall = (sum(gf) - sum(bf)) / len(ids)
        dlo, dhi = paired_delta_ci(bf, gf, B, rng, args.alpha)
        b, c = discordant(base, grnd, ids)
        p_mc = mcnemar_exact(b, c)
        axes = {}
        for ax in AXES:
            ax_ids = [i for i in ids if base[i]["category"] == ax]
            if not ax_ids:
                continue
            bfa = [int(base[i]["correct"]) for i in ax_ids]
            gfa = [int(grnd[i]["correct"]) for i in ax_ids]
            ba, ca = discordant(base, grnd, ax_ids)
            axes[ax] = {
                "n": len(ax_ids),
                "delta": (sum(gfa) - sum(bfa)) / len(ax_ids),
                "b": ba, "c": ca, "p_mcnemar": mcnemar_exact(ba, ca),
            }
        report["remedy"].append({
            "model": LABELS[m], "n": len(ids),
            "acc_baseline": sum(bf) / len(ids), "acc_grounded": sum(gf) / len(ids),
            "delta": d_overall, "delta_ci95": [dlo, dhi],
            "mcnemar_b_baseOnly": b, "mcnemar_c_grndOnly": c,
            "p_mcnemar": p_mc, "sig": stars(p_mc), "by_axis": axes,
        })

    # 3. Pairwise model comparison (paired by item, per prompt) --------------
    for p in ("baseline", "grounded"):
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                ma, mb = present[i], present[j]
                ca, cb = data[ma][p], data[mb][p]
                if not ca or not cb:
                    continue
                ids = sorted(set(ca) & set(cb))
                # b = A correct & B wrong; c = A wrong & B correct
                b = sum(1 for x in ids if ca[x]["correct"] and not cb[x]["correct"])
                c = sum(1 for x in ids if not ca[x]["correct"] and cb[x]["correct"])
                pv = mcnemar_exact(b, c)
                report["model_pairwise"].append({
                    "prompt": p, "model_a": LABELS[ma], "model_b": LABELS[mb],
                    "acc_a": sum(ca[x]["correct"] for x in ids) / len(ids),
                    "acc_b": sum(cb[x]["correct"] for x in ids) / len(ids),
                    "a_better": b, "b_better": c, "p_mcnemar": pv, "sig": stars(pv),
                })

    # ---- write JSON ---------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "significance.json").write_text(json.dumps(report, indent=2))

    # ---- write Markdown -----------------------------------------------------
    L = []
    L.append("# AD-VQA60 — statistical significance\n")
    L.append(f"Bootstrap = {B:,} resamples · seed = {args.seed} · α = {args.alpha} · "
             f"chance = {CHANCE:.0%}. Correctness is strict (empty prediction = incorrect, "
             "denominator = 60), so all conditions are fully paired by item.\n")

    L.append("\n## 1. Accuracy vs. chance (25%)\n")
    L.append("| Model | Prompt | Acc | 95% CI | p vs chance | |")
    L.append("|---|---|--:|---|--:|:--|")
    for r in report["accuracy_vs_chance"]:
        lo, hi = r["ci95"]
        L.append(f"| {r['model']} | {r['prompt']} | {fmt_pct(r['accuracy'])} | "
                 f"[{fmt_pct(lo)}, {fmt_pct(hi)}] | {r['p_vs_chance']:.4f} | {r['sig']} |")

    L.append("\n## 2. Grounded-prompt remedy (baseline → grounded, paired)\n")
    L.append("| Model | Base | Grnd | Δ | 95% CI on Δ | McNemar b/c | p | |")
    L.append("|---|--:|--:|--:|---|:--:|--:|:--|")
    for r in report["remedy"]:
        lo, hi = r["delta_ci95"]
        sign = "+" if r["delta"] >= 0 else ""
        L.append(f"| {r['model']} | {fmt_pct(r['acc_baseline'])} | {fmt_pct(r['acc_grounded'])} | "
                 f"{sign}{100*r['delta']:.1f} pt | [{100*lo:+.1f}, {100*hi:+.1f}] | "
                 f"{r['mcnemar_b_baseOnly']}/{r['mcnemar_c_grndOnly']} | {r['p_mcnemar']:.4f} | {r['sig']} |")
    L.append("\n*Per-axis remedy (McNemar):*\n")
    L.append("| Model | Axis | Δ | b/c | p |")
    L.append("|---|---|--:|:--:|--:|")
    for r in report["remedy"]:
        for ax, a in r["by_axis"].items():
            sign = "+" if a["delta"] >= 0 else ""
            L.append(f"| {r['model']} | {ax} | {sign}{100*a['delta']:.1f} pt | "
                     f"{a['b']}/{a['c']} | {a['p_mcnemar']:.4f} |")

    L.append("\n## 3. Pairwise model comparison (paired by item, McNemar)\n")
    L.append("| Prompt | A vs B | Acc A | Acc B | wins A/B | p | |")
    L.append("|---|---|--:|--:|:--:|--:|:--|")
    for r in report["model_pairwise"]:
        L.append(f"| {r['prompt']} | {r['model_a']} vs {r['model_b']} | {fmt_pct(r['acc_a'])} | "
                 f"{fmt_pct(r['acc_b'])} | {r['a_better']}/{r['b_better']} | "
                 f"{r['p_mcnemar']:.4f} | {r['sig']} |")
    L.append("\n_Significance: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant._")

    (OUTPUT_DIR / "significance.md").write_text("\n".join(L) + "\n")

    print("\n".join(L))
    print(f"\nWrote {OUTPUT_DIR/'significance.json'} and {OUTPUT_DIR/'significance.md'}")


if __name__ == "__main__":
    main()
