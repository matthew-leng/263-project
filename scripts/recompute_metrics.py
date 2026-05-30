#!/usr/bin/env python3
"""Recompute metrics_summary.json + per_entry_metrics.json from saved raw_results.json
(no model re-query). Use after changing a metric. Heuristic metrics by default."""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv()  # so --llm-judge can reach OPENAI_API_KEY
from src.dataset import DrivingQADataset
from src.metrics.accuracy import AccuracyMetric
from src.metrics.faithfulness import FaithfulnessMetric
from src.metrics.hallucination import HallucinationMetric
from src.metrics.consistency import ConsistencyMetric

use_judge = "--llm-judge" in sys.argv
entries = list(DrivingQADataset("data/dataset.json"))

for raw_path in sorted(Path("results").glob("*/*/raw_results.json")):
    results = json.load(open(raw_path))
    acc = AccuracyMetric().compute(results)
    faith = FaithfulnessMetric(use_llm_judge=use_judge).compute(results)
    hall = HallucinationMetric().compute(results)
    cons = ConsistencyMetric(use_llm_judge=use_judge).compute(results, entries)
    summary = {
        "model": results[0].get("model", "?"),
        "prompt_mode": results[0].get("prompt_mode", raw_path.parent.name),
        "timestamp": datetime.now().isoformat(),
        "num_entries": len(results),
        "num_errors": sum(1 for r in results if r.get("error")),
        "num_unparseable": sum(1 for r in results if not r.get("error") and not (r.get("predicted_answer") or "").strip()),
        "metrics": {"accuracy": acc, "faithfulness": faith, "hallucination": hall, "consistency": cons},
    }
    json.dump(summary, open(raw_path.parent / "metrics_summary.json", "w"), indent=2)
    per = {"accuracy": AccuracyMetric().per_entry(results),
           "hallucination": HallucinationMetric().per_entry_summary(results),
           "faithfulness": faith.get("per_entry", []),
           "consistency": cons.get("per_entry", [])}
    json.dump(per, open(raw_path.parent / "per_entry_metrics.json", "w"), indent=2)
    name = str(raw_path.parent).replace("results/", "")
    print(f"{name:48s} acc {acc['overall']['accuracy']:.3f}  faith {faith.get('mean_faithfulness')}  "
          f"halluc {hall.get('hallucination_rate')}  cons {cons.get('mean_consistency')}")

if use_judge:
    try:
        from src.models.gpt4o import usage_report
        total, lines = usage_report()
        if lines:
            print("\n=== judge (OpenAI) cost this recompute ===")
            for ln in lines:
                print(ln)
            print(f"  TOTAL: ${total:.4f}")
    except Exception:
        pass
