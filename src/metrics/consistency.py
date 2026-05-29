"""Answer-reasoning consistency metric.

Checks whether the model's chain-of-thought reasoning logically supports
the answer it ultimately chose.

Uses GPT-4o-mini as judge when available; falls back to a heuristic
that checks whether the answer letter appears in the reasoning.
"""
import re

CONSISTENCY_SYSTEM = (
    "You are an expert evaluator for autonomous driving vision-language models. "
    "Your task is to assess whether a model's chain-of-thought reasoning logically "
    "leads to and supports the stated final answer."
)

CONSISTENCY_USER_TMPL = (
    "Question: {question}\n\n"
    "Options:\n{options}\n\n"
    "Model's reasoning:\n{reasoning}\n\n"
    "Model's stated answer: {answer}\n\n"
    "Assess consistency:\n"
    "- Does the reasoning support selecting option {answer}?\n"
    "- Does the reasoning contradict or suggest a different option?\n"
    "- Is the reasoning logically coherent?\n\n"
    "Score from 0.0 to 1.0:\n"
    "  1.0 = reasoning clearly and directly supports the stated answer\n"
    "  0.5 = reasoning is ambiguous or partially supports the answer\n"
    "  0.0 = reasoning contradicts the stated answer or is incoherent\n\n"
    "Respond with ONLY a JSON object: {{\"score\": <float>, \"explanation\": \"<brief>\"}}"
)


def _heuristic_consistency(reasoning: str, answer: str, options: dict) -> float:
    """Simple heuristic: check if reasoning mentions the chosen option's content."""
    if not reasoning or not answer or answer not in options:
        return 0.5

    chosen_text = options[answer].lower()
    reasoning_lower = reasoning.lower()

    # Check if key words from the chosen option appear in reasoning
    words = [w for w in chosen_text.split() if len(w) > 3]
    if not words:
        return 0.5

    matches = sum(1 for w in words if w in reasoning_lower)
    base_score = matches / len(words)

    # Penalize if reasoning seems to favor a different option
    other_options = {k: v for k, v in options.items() if k != answer}
    for other_letter, other_text in other_options.items():
        # Rough signal: explicit statements like "option B" or "B is correct"
        if re.search(rf"\boption\s+{other_letter}\b|\b{other_letter}\s+is\s+correct\b", reasoning_lower):
            base_score -= 0.3

    return max(0.0, min(1.0, base_score))


class ConsistencyMetric:
    def __init__(self, use_llm_judge: bool = True):
        self.use_llm_judge = use_llm_judge
        self._judge = None

    def _get_judge(self):
        if self._judge is None:
            try:
                from src.models.gpt4o import GPT4oMiniJudge
                self._judge = GPT4oMiniJudge()
            except Exception:
                self._judge = None
        return self._judge

    def score_entry(self, result: dict, entry: dict) -> dict:
        reasoning = result.get("reasoning", "")
        answer = result.get("predicted_answer", "")
        options = entry.get("options", {})
        question = entry.get("question", "")

        if not reasoning or not answer:
            return {"id": result["id"], "consistency_score": None, "method": "skipped"}

        score = None
        explanation = ""
        method = "fallback"

        if self.use_llm_judge:
            judge = self._get_judge()
            if judge:
                try:
                    import json as _json
                    option_text = "\n".join(f"{k}) {v}" for k, v in options.items())
                    user_prompt = CONSISTENCY_USER_TMPL.format(
                        question=question,
                        options=option_text,
                        reasoning=reasoning[:2000],
                        answer=answer,
                    )
                    raw = judge.judge(CONSISTENCY_SYSTEM, user_prompt)
                    parsed = _json.loads(raw.strip())
                    score = float(parsed["score"])
                    explanation = parsed.get("explanation", "")
                    method = "llm_judge"
                except Exception:
                    pass

        if score is None:
            score = _heuristic_consistency(reasoning, answer, options)
            method = "heuristic"
            explanation = "keyword heuristic"

        return {
            "id": result["id"],
            "consistency_score": round(score, 3),
            "method": method,
            "explanation": explanation,
            "category": result.get("category"),
        }

    def compute(self, results: list[dict], entries: list[dict]) -> dict:
        entry_map = {e["id"]: e for e in entries}
        scored = [
            self.score_entry(r, entry_map[r["id"]])
            for r in results
            if not r.get("error") and r["id"] in entry_map
        ]
        valid = [s for s in scored if s["consistency_score"] is not None]

        if not valid:
            return {"mean_consistency": None, "per_category": {}, "per_entry": scored}

        mean = sum(s["consistency_score"] for s in valid) / len(valid)

        by_cat: dict = {}
        for s in valid:
            cat = s.get("category", "unknown")
            by_cat.setdefault(cat, [])
            by_cat[cat].append(s["consistency_score"])

        per_cat = {cat: round(sum(v) / len(v), 3) for cat, v in by_cat.items()}

        return {
            "mean_consistency": round(mean, 3),
            "per_category": per_cat,
            "per_entry": scored,
        }
