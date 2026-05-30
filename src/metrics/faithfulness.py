"""Faithfulness metric: does the model's CoT cite visual evidence that is actually present?

Uses GPT-4o-mini as an LLM judge when available, with a keyword-overlap fallback.
"""
import re
from typing import Optional


FAITHFULNESS_SYSTEM = (
    "You are an expert evaluator for autonomous driving vision-language models. "
    "Your task is to assess whether a model's chain-of-thought reasoning faithfully "
    "references only visual elements that are actually present in the described scene."
)

FAITHFULNESS_USER_TMPL = (
    "Visual elements confirmed to be present in the image: {elements}\n\n"
    "Model's reasoning:\n{reasoning}\n\n"
    "Evaluate whether the reasoning:\n"
    "1. Only references objects/features from the confirmed list (or reasonable scene context).\n"
    "2. Does NOT fabricate objects not on the confirmed list.\n"
    "3. Makes correct spatial/temporal/3D claims.\n\n"
    "Score from 0.0 to 1.0 where:\n"
    "  1.0 = all claims are grounded and accurate\n"
    "  0.5 = some unverifiable claims but no clear fabrications\n"
    "  0.0 = clear hallucinations or fabricated visual evidence\n\n"
    "Respond with ONLY a JSON object: {{\"score\": <float>, \"explanation\": \"<brief>\"}}"
)


# Coarse object classes -> trigger words. Used to measure, of the object classes a
# model's reasoning references, what fraction are actually present in the scene
# (a precision-style faithfulness proxy robust to verbose visual_element phrasings).
_OBJ_CLASSES = {
    "car": ["car", "sedan", "suv", "van", "minivan", "jeep", "pickup", "taxi", "hatchback", "vehicle"],
    "truck": ["truck", "lorry", "logistics"],
    "bus": ["bus"],
    "two_wheeler": ["motorcycle", "motorbike", "scooter", "bicycle", "bike", "cyclist", "moped", "pmd"],
    "person": ["pedestrian", "person", "people", "jaywalker"],
    "cone": ["cone"],
    "barrier": ["barrier", "guardrail", "guard rail", "railing", "median"],
    "light": ["traffic light", "traffic signal", "signal light", "stoplight"],
    "sign": ["road sign", "street sign", "signpost", "no turn"],
    # rarely-present classes; citing them unprompted is usually a hallucination
    "rare": ["train", "tram", "ambulance", "fire truck", "police car", "helicopter",
             "airplane", "boat", "animal", " dog", "horse", "cow"],
}


def _classes_in(text: str) -> set:
    t = text.lower()
    return {cls for cls, words in _OBJ_CLASSES.items() if any(w in t for w in words)}


def _keyword_fallback(reasoning: str, visual_elements: list[str]):
    """Precision-style faithfulness proxy: of the object classes the reasoning cites,
    what fraction are actually present in the scene's visual_elements?"""
    if not reasoning:
        return 0.5
    present = _classes_in(" . ".join(visual_elements)) if visual_elements else set()
    mentioned = _classes_in(reasoning)
    if not mentioned:
        return 0.6  # no concrete object claims to (dis)confirm -> mildly neutral
    score = len(mentioned & present) / len(mentioned)
    if "rare" in mentioned and "rare" not in present:   # implausible object cited
        score = max(0.0, score - 0.2)
    return round(score, 3)


class FaithfulnessMetric:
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

    def score_entry(self, result: dict) -> dict:
        reasoning = result.get("reasoning", "")
        visual_elements = result.get("visual_elements", [])

        if not reasoning:
            return {"id": result["id"], "faithfulness_score": None, "method": "skipped", "explanation": "no reasoning"}

        score = None
        explanation = ""
        method = "fallback"

        if self.use_llm_judge:
            judge = self._get_judge()
            if judge:
                try:
                    import json as _json
                    user_prompt = FAITHFULNESS_USER_TMPL.format(
                        elements=", ".join(visual_elements),
                        reasoning=reasoning[:2000],
                    )
                    raw = judge.judge(FAITHFULNESS_SYSTEM, user_prompt)
                    parsed = _json.loads(raw.strip())
                    score = float(parsed["score"])
                    explanation = parsed.get("explanation", "")
                    method = "llm_judge"
                except Exception:
                    pass

        if score is None:
            score = _keyword_fallback(reasoning, visual_elements)
            method = "keyword_fallback"
            explanation = "keyword overlap heuristic"

        return {
            "id": result["id"],
            "faithfulness_score": round(score, 3),
            "method": method,
            "explanation": explanation,
            "category": result.get("category"),
        }

    def compute(self, results: list[dict]) -> dict:
        scored = [self.score_entry(r) for r in results if not r.get("error")]
        valid = [s for s in scored if s["faithfulness_score"] is not None]

        if not valid:
            return {"mean_faithfulness": None, "per_category": {}, "per_entry": scored}

        mean = sum(s["faithfulness_score"] for s in valid) / len(valid)

        by_cat: dict = {}
        for s in valid:
            cat = s.get("category", "unknown")
            by_cat.setdefault(cat, [])
            by_cat[cat].append(s["faithfulness_score"])

        per_cat = {
            cat: round(sum(v) / len(v), 3) for cat, v in by_cat.items()
        }

        return {
            "mean_faithfulness": round(mean, 3),
            "per_category": per_cat,
            "per_entry": scored,
        }
