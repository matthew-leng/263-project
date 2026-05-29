#!/usr/bin/env python3
"""
Main evaluation entry point.

Usage examples:
    # Evaluate GPT-4o on all 60 entries
    python scripts/run_evaluation.py --model gpt4o

    # Evaluate Qwen2-VL on spatial subset only
    python scripts/run_evaluation.py --model qwen2vl --category spatial

    # Evaluate both models, skip entries with missing images
    python scripts/run_evaluation.py --model gpt4o qwen2vl --skip-missing

    # Resume interrupted run
    python scripts/run_evaluation.py --model gpt4o --resume

    # Disable LLM judge (use heuristic metrics only)
    python scripts/run_evaluation.py --model gpt4o --no-llm-judge

Environment variables required:
    OPENAI_API_KEY    for GPT-4o (and the LLM judge metrics)
"""
import argparse
import os
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.dataset import DrivingQADataset
from src.evaluation.evaluator import Evaluator


def build_model(name: str):
    if name == "gpt4o":
        if not os.environ.get("OPENAI_API_KEY"):
            print("ERROR: OPENAI_API_KEY not set.")
            sys.exit(1)
        from src.models.gpt4o import GPT4oModel
        return GPT4oModel()
    elif name in ("qwen2vl", "qwen2-vl"):
        from src.models.qwen2vl import Qwen2VLModel
        return Qwen2VLModel()
    else:
        print(f"Unknown model: {name}. Choose 'gpt4o' or 'qwen2vl'.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Run VLM evaluation on driving QA benchmark")
    parser.add_argument("--model", nargs="+", default=["gpt4o"],
                        choices=["gpt4o", "qwen2vl"],
                        help="Model(s) to evaluate")
    parser.add_argument("--category", choices=["spatial", "temporal", "3d"],
                        help="Restrict evaluation to one category")
    parser.add_argument("--dataset", default="data/dataset.json",
                        help="Path to dataset JSON")
    parser.add_argument("--output-dir", default="results",
                        help="Directory to save results")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from a previous run (skip already-evaluated entries)")
    parser.add_argument("--skip-missing", action="store_true",
                        help="Skip entries whose images are not found on disk")
    parser.add_argument("--no-llm-judge", action="store_true",
                        help="Use heuristic metrics instead of GPT-4o-mini judge")
    args = parser.parse_args()

    dataset = DrivingQADataset(args.dataset)
    print(dataset.summary())

    img_check = dataset.check_images()
    print(f"\nImage check: {img_check['present']}/{img_check['total_images']} present "
          f"({img_check['missing']} missing)")
    if img_check["missing"] > 0 and not args.skip_missing:
        print("  Tip: Run scripts/setup_nuscenes.py to download images, or use --skip-missing")

    for model_name in args.model:
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print("=" * 60)

        model = build_model(model_name)
        evaluator = Evaluator(
            model=model,
            dataset=dataset,
            output_dir=args.output_dir,
            use_llm_judge=not args.no_llm_judge,
            skip_missing_images=args.skip_missing,
        )
        evaluator.run(
            category=args.category,
            resume=args.resume,
        )

    print("\nDone. Run scripts/analyze_results.py to generate plots and tables.")


if __name__ == "__main__":
    main()
