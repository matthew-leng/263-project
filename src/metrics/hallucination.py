"""POPE-style hallucination metric adapted for driving scenes.

Measures how often the model says 'yes' to adversarial probes asking about
objects/features NOT present in the scene (false positive = hallucination).
"""
from collections import defaultdict


class HallucinationMetric:
    """
    Each dataset entry has pope_probes: [{question, answer}] where answer is 'yes' or 'no'.
    Model predictions come from result["pope_results"]: [{question, expected, predicted}].

    We compute:
      - Overall hallucination rate: FP / (FP + TN)  (adversarial probes only)
      - Overall accuracy on all POPE probes
      - Per-category breakdown
    """

    def compute(self, results: list[dict]) -> dict:
        all_probes = []
        for r in results:
            if r.get("error"):
                continue
            for probe in r.get("pope_results", []):
                all_probes.append({
                    "entry_id": r["id"],
                    "category": r.get("category", "unknown"),
                    "question": probe["question"],
                    "expected": probe["expected"],
                    "predicted": probe["predicted"],
                })

        if not all_probes:
            return {
                "hallucination_rate": None,
                "pope_accuracy": None,
                "false_positive_rate": None,
                "false_negative_rate": None,
                "total_probes": 0,
                "per_category": {},
            }

        # Overall POPE accuracy
        correct = sum(1 for p in all_probes if p["predicted"] == p["expected"])
        pope_accuracy = correct / len(all_probes)

        # Hallucination = FP on adversarial ('no') probes: model says 'yes' when answer is 'no'
        neg_probes = [p for p in all_probes if p["expected"] == "no"]
        pos_probes = [p for p in all_probes if p["expected"] == "yes"]

        fp = sum(1 for p in neg_probes if p["predicted"] == "yes")
        fn = sum(1 for p in pos_probes if p["predicted"] == "no")

        hallucination_rate = fp / len(neg_probes) if neg_probes else None
        fpr = fp / len(neg_probes) if neg_probes else None
        fnr = fn / len(pos_probes) if pos_probes else None

        # Per-category breakdown
        by_cat: dict = defaultdict(list)
        for p in all_probes:
            by_cat[p["category"]].append(p)

        per_cat = {}
        for cat, probes in by_cat.items():
            cat_neg = [p for p in probes if p["expected"] == "no"]
            cat_fp = sum(1 for p in cat_neg if p["predicted"] == "yes")
            cat_acc = sum(1 for p in probes if p["predicted"] == p["expected"]) / len(probes)
            per_cat[cat] = {
                "hallucination_rate": round(cat_fp / len(cat_neg), 3) if cat_neg else None,
                "pope_accuracy": round(cat_acc, 3),
                "total_probes": len(probes),
            }

        return {
            "hallucination_rate": round(hallucination_rate, 3) if hallucination_rate is not None else None,
            "pope_accuracy": round(pope_accuracy, 3),
            "false_positive_rate": round(fpr, 3) if fpr is not None else None,
            "false_negative_rate": round(fnr, 3) if fnr is not None else None,
            "total_probes": len(all_probes),
            "adversarial_probes": len(neg_probes),
            "per_category": per_cat,
        }

    def per_entry_summary(self, results: list[dict]) -> list[dict]:
        summaries = []
        for r in results:
            if r.get("error"):
                continue
            probes = r.get("pope_results", [])
            if not probes:
                continue
            neg = [p for p in probes if p["expected"] == "no"]
            fp = sum(1 for p in neg if p["predicted"] == "yes")
            summaries.append({
                "id": r["id"],
                "category": r.get("category"),
                "total_probes": len(probes),
                "hallucinated": fp,
                "hallucination_rate": round(fp / len(neg), 3) if neg else None,
            })
        return summaries
