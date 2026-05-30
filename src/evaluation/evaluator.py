"""Main evaluation loop: runs a VLM over the dataset, collects results, computes all metrics."""
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from src.dataset import DrivingQADataset
from src.metrics.accuracy import AccuracyMetric
from src.metrics.faithfulness import FaithfulnessMetric
from src.metrics.hallucination import HallucinationMetric
from src.metrics.consistency import ConsistencyMetric


class Evaluator:
    def __init__(
        self,
        model,
        dataset: DrivingQADataset,
        output_dir: str = "results",
        use_llm_judge: bool = True,
        skip_missing_images: bool = False,
        prompt_mode: str = "baseline",
    ):
        self.model = model
        self.dataset = dataset
        self.prompt_mode = prompt_mode
        # results/<model>/<prompt_mode>/
        self.output_dir = Path(output_dir) / model.model_name.replace("/", "_") / prompt_mode
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_llm_judge = use_llm_judge
        self.skip_missing_images = skip_missing_images

    def run(
        self,
        entries: Optional[list[dict]] = None,
        category: Optional[str] = None,
        resume: bool = True,
    ) -> dict:
        """Run evaluation. Returns full results dict."""
        if entries is None:
            if category:
                entries = self.dataset.filter(category=category)
            else:
                entries = list(self.dataset)

        raw_results_path = self.output_dir / "raw_results.json"

        # Resume: load previously completed entries
        completed_ids: set = set()
        existing_results: list = []
        if resume and raw_results_path.exists():
            with open(raw_results_path) as f:
                existing_results = json.load(f)
            completed_ids = {r["id"] for r in existing_results}
            print(f"Resuming: {len(completed_ids)} entries already completed.")

        results = list(existing_results)
        pending = [e for e in entries if e["id"] not in completed_ids]

        if not pending:
            print("All entries already evaluated.")
        else:
            print(f"Evaluating {len(pending)} entries with {self.model.model_name}...")
            for entry in tqdm(pending, desc=self.model.model_name):
                # Check images exist
                images_exist = any(Path(p).exists() for p in entry["image_paths"])
                if not images_exist and self.skip_missing_images:
                    print(f"  Skipping {entry['id']}: images not found")
                    continue

                try:
                    result = self.model.evaluate_entry(entry, prompt_mode=self.prompt_mode)
                except Exception as e:
                    result = {
                        "id": entry["id"],
                        "model": self.model.model_name,
                        "error": str(e),
                        "raw_response": "",
                        "reasoning": "",
                        "predicted_answer": "",
                        "gold_answer": entry["gold_answer"],
                        "pope_results": [],
                        "category": entry["category"],
                        "subcategory": entry["subcategory"],
                        "scene_type": entry["scene_type"],
                        "difficulty": entry["difficulty"],
                        "input_type": entry["input_type"],
                        "visual_elements": entry.get("visual_elements", []),
                    }

                results.append(result)

                # Save after each entry for crash recovery
                with open(raw_results_path, "w") as f:
                    json.dump(results, f, indent=2)

                time.sleep(0.1)  # avoid rate limits

        # Compute metrics
        print("Computing metrics...")
        accuracy_metric = AccuracyMetric()
        faithfulness_metric = FaithfulnessMetric(use_llm_judge=self.use_llm_judge)
        hallucination_metric = HallucinationMetric()
        consistency_metric = ConsistencyMetric(use_llm_judge=self.use_llm_judge)

        accuracy = accuracy_metric.compute(results)
        faithfulness = faithfulness_metric.compute(results)
        hallucination = hallucination_metric.compute(results)
        consistency = consistency_metric.compute(results, list(self.dataset))

        summary = {
            "model": self.model.model_name,
            "prompt_mode": self.prompt_mode,
            "timestamp": datetime.now().isoformat(),
            "num_entries": len(results),
            "num_errors": sum(1 for r in results if r.get("error")),
            "num_unparseable": sum(1 for r in results if not r.get("error") and not (r.get("predicted_answer") or "").strip()),
            "metrics": {
                "accuracy": accuracy,
                "faithfulness": faithfulness,
                "hallucination": hallucination,
                "consistency": consistency,
            },
        }

        # Save summary
        summary_path = self.output_dir / "metrics_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Save per-entry breakdown
        per_entry_path = self.output_dir / "per_entry_metrics.json"
        per_entry = {
            "accuracy": accuracy_metric.per_entry(results),
            "hallucination": hallucination_metric.per_entry_summary(results),
            "faithfulness": faithfulness.get("per_entry", []),
            "consistency": consistency.get("per_entry", []),
        }
        with open(per_entry_path, "w") as f:
            json.dump(per_entry, f, indent=2)

        print(f"\nResults saved to {self.output_dir}/")
        self._print_summary(summary)

        return {"summary": summary, "results": results, "per_entry": per_entry}

    def _print_summary(self, summary: dict):
        m = summary["metrics"]
        acc = m["accuracy"]["overall"]
        print("\n" + "=" * 50)
        print(f"Model: {summary['model']}")
        print(f"Entries: {summary['num_entries']} ({summary['num_errors']} errors)")
        print(f"\nOverall Accuracy:    {acc['accuracy']:.1%}  ({acc['correct']}/{acc['total']})")

        if m["accuracy"]["by_category"]:
            print("\nAccuracy by Category:")
            for cat, v in sorted(m["accuracy"]["by_category"].items()):
                if v["accuracy"] is not None:
                    print(f"  {cat:<12}: {v['accuracy']:.1%}  ({v['correct']}/{v['total']})")

        if m["faithfulness"]["mean_faithfulness"] is not None:
            print(f"\nFaithfulness:        {m['faithfulness']['mean_faithfulness']:.3f}")

        if m["hallucination"]["hallucination_rate"] is not None:
            print(f"Hallucination Rate:  {m['hallucination']['hallucination_rate']:.3f}  "
                  f"(POPE accuracy: {m['hallucination']['pope_accuracy']:.3f})")

        if m["consistency"]["mean_consistency"] is not None:
            print(f"Consistency:         {m['consistency']['mean_consistency']:.3f}")

        print("=" * 50)
