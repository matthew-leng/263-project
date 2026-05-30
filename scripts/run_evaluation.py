#!/usr/bin/env python3
"""
Main evaluation entry point.

Usage examples:
    # Both local models, both prompt variants (baseline + grounded), all 60 entries
    python scripts/run_evaluation.py --model qwen2vl qwen3vl --prompt baseline grounded

    # Just Qwen2-VL baseline
    python scripts/run_evaluation.py --model qwen2vl --prompt baseline

    # GPT-4o (needs OPENAI_API_KEY)
    python scripts/run_evaluation.py --model gpt4o --prompt baseline

    # Restrict to one category / resume / heuristic-only metrics
    python scripts/run_evaluation.py --model qwen2vl --category spatial
    python scripts/run_evaluation.py --model qwen2vl --resume
    python scripts/run_evaluation.py --model qwen2vl --no-llm-judge

Results are written to results/<model>/<prompt_mode>/.
Environment variables:
    OPENAI_API_KEY    required only for gpt4o and the GPT-judge metrics.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.dataset import DrivingQADataset
from src.evaluation.evaluator import Evaluator


def build_model(name: str):
    if name == "gpt4o":
        if not os.environ.get("OPENAI_API_KEY"):
            print("ERROR: OPENAI_API_KEY not set (needed for gpt4o).")
            sys.exit(1)
        from src.models.gpt4o import GPT4oModel
        return GPT4oModel()
    elif name in ("qwen2vl", "qwen2-vl"):
        from src.models.qwen2vl import Qwen2VLModel
        return Qwen2VLModel()
    elif name in ("qwen3vl", "qwen3-vl"):
        from src.models.qwen3vl import Qwen3VLModel
        return Qwen3VLModel()
    else:
        print(f"Unknown model: {name}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Run VLM evaluation on the AD-VQA60 benchmark")
    parser.add_argument("--model", nargs="+", default=["qwen2vl"],
                        choices=["gpt4o", "qwen2vl", "qwen3vl"],
                        help="Model(s) to evaluate")
    parser.add_argument("--prompt", nargs="+", default=["baseline"],
                        choices=["baseline", "grounded"],
                        help="Prompt variant(s): baseline (vanilla CoT) and/or grounded (remedy)")
    parser.add_argument("--category", choices=["spatial", "temporal", "3d"],
                        help="Restrict evaluation to one category")
    parser.add_argument("--dataset", default="data/dataset.json")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from a previous run (skip already-evaluated entries)")
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N entries (for smoke tests)")
    parser.add_argument("--no-llm-judge", action="store_true",
                        help="Use heuristic metrics instead of a GPT judge (also avoids needing an API key)")
    args = parser.parse_args()

    dataset = DrivingQADataset(args.dataset)
    print(dataset.summary())
    img_check = dataset.check_images()
    print(f"\nImage check: {img_check['present']}/{img_check['total_images']} present "
          f"({img_check['missing']} missing)")
    if img_check["missing"] > 0 and not args.skip_missing:
        print("  Tip: run scripts/setup_nuscenes.py to populate images, or use --skip-missing")

    entries = dataset.filter(category=args.category) if args.category else list(dataset)
    if args.limit:
        entries = entries[:args.limit]
        print(f"\n(limit) evaluating only {len(entries)} entries: {[e['id'] for e in entries]}")

    for model_name in args.model:
        model = build_model(model_name)   # load once, reuse across prompt variants
        for prompt_mode in args.prompt:
            print(f"\n{'='*64}\nEvaluating: {model_name}  |  prompt={prompt_mode}\n{'='*64}")
            evaluator = Evaluator(
                model=model,
                dataset=dataset,
                output_dir=args.output_dir,
                use_llm_judge=not args.no_llm_judge,
                skip_missing_images=args.skip_missing,
                prompt_mode=prompt_mode,
            )
            evaluator.run(entries=entries, resume=args.resume)

    try:
        from src.models.gpt4o import usage_report
        total, lines = usage_report()
        if lines:
            print("\n=== OpenAI token usage / cost (this run) ===")
            for ln in lines:
                print(ln)
            print(f"  TOTAL: ${total:.4f}")
    except Exception:
        pass

    print("\nDone. Run scripts/analyze_results.py to generate plots and tables.")


if __name__ == "__main__":
    main()
