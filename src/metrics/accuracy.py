"""Per-category accuracy metric."""
from collections import defaultdict
from typing import Optional


class AccuracyMetric:
    """Computes exact-match accuracy on MCQ answers.

    Groups results by category, subcategory, scene_type, difficulty, and input_type.
    """

    def compute(self, results: list[dict]) -> dict:
        valid = [r for r in results if not r.get("error") and r.get("predicted_answer")]

        def _acc(subset):
            if not subset:
                return {"correct": 0, "total": 0, "accuracy": None}
            correct = sum(1 for r in subset if r["predicted_answer"] == r["gold_answer"])
            return {"correct": correct, "total": len(subset), "accuracy": correct / len(subset)}

        overall = _acc(valid)

        by_category: dict = defaultdict(list)
        by_subcategory: dict = defaultdict(list)
        by_scene_type: dict = defaultdict(list)
        by_difficulty: dict = defaultdict(list)
        by_input_type: dict = defaultdict(list)

        for r in valid:
            by_category[r.get("category", "unknown")].append(r)
            by_subcategory[r.get("subcategory", "unknown")].append(r)
            by_scene_type[r.get("scene_type", "unknown")].append(r)
            by_difficulty[r.get("difficulty", "unknown")].append(r)
            by_input_type[r.get("input_type", "unknown")].append(r)

        return {
            "overall": overall,
            "by_category": {k: _acc(v) for k, v in by_category.items()},
            "by_subcategory": {k: _acc(v) for k, v in by_subcategory.items()},
            "by_scene_type": {k: _acc(v) for k, v in by_scene_type.items()},
            "by_difficulty": {k: _acc(v) for k, v in by_difficulty.items()},
            "by_input_type": {k: _acc(v) for k, v in by_input_type.items()},
        }

    def per_entry(self, results: list[dict]) -> list[dict]:
        return [
            {
                "id": r["id"],
                "predicted": r.get("predicted_answer", ""),
                "gold": r["gold_answer"],
                "correct": r.get("predicted_answer", "") == r["gold_answer"],
                "category": r.get("category"),
                "difficulty": r.get("difficulty"),
            }
            for r in results
        ]
