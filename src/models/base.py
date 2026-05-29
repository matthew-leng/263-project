"""Base class for VLM wrappers."""
import base64
import re
from abc import ABC, abstractmethod
from pathlib import Path


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_prompt(entry: dict) -> str:
    opts = entry["options"]
    option_text = "\n".join(f"{k}) {v}" for k, v in opts.items())
    return (
        "You are evaluating a driving scene for an autonomous driving safety benchmark.\n"
        "Examine the provided image(s) carefully.\n\n"
        f"Question: {entry['question']}\n\n"
        f"Options:\n{option_text}\n\n"
        "Instructions:\n"
        "1. Describe what you observe in the image(s) that is relevant to the question.\n"
        "2. Analyze the visual evidence step by step.\n"
        "3. Select the best answer.\n\n"
        "Respond in EXACTLY this format (keep tags):\n"
        "REASONING: <your step-by-step analysis>\n"
        "ANSWER: <single letter A, B, C, or D>"
    )


def build_pope_prompt(probe_question: str) -> str:
    return (
        "Look carefully at the image. Answer the following question with only 'yes' or 'no'.\n\n"
        f"Question: {probe_question}\n\n"
        "Answer (yes/no only):"
    )


def parse_answer(response_text: str) -> tuple[str, str]:
    """Return (reasoning, answer_letter). Answer is '' if not found."""
    reasoning = ""
    answer = ""

    reasoning_match = re.search(r"REASONING:\s*(.*?)(?=ANSWER:|$)", response_text, re.DOTALL | re.IGNORECASE)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()

    answer_match = re.search(r"ANSWER:\s*([ABCD])", response_text, re.IGNORECASE)
    if answer_match:
        answer = answer_match.group(1).upper()
    else:
        # Fallback: last standalone letter A-D
        fallback = re.findall(r"\b([ABCD])\b", response_text.upper())
        if fallback:
            answer = fallback[-1]

    return reasoning, answer


def parse_pope_answer(response_text: str) -> str:
    """Return 'yes' or 'no' from a POPE probe response."""
    text = response_text.strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    if "yes" in text:
        return "yes"
    if "no" in text:
        return "no"
    return "unknown"


class BaseVLM(ABC):
    """Abstract base for all VLM wrappers."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def query(self, image_paths: list[str], prompt: str) -> str:
        """Send image(s) + prompt to the model, return raw response text."""

    def evaluate_entry(self, entry: dict) -> dict:
        """Run main QA + POPE probes on a dataset entry."""
        image_paths = [p for p in entry["image_paths"] if Path(p).exists()]
        if not image_paths:
            return {
                "id": entry["id"],
                "model": self.model_name,
                "error": "images_not_found",
                "raw_response": "",
                "reasoning": "",
                "predicted_answer": "",
                "gold_answer": entry["gold_answer"],
                "pope_results": [],
            }

        prompt = build_prompt(entry)
        raw = self.query(image_paths, prompt)
        reasoning, predicted = parse_answer(raw)

        pope_results = []
        for probe in entry.get("pope_probes", []):
            pope_raw = self.query([image_paths[0]], build_pope_prompt(probe["question"]))
            pope_results.append({
                "question": probe["question"],
                "expected": probe["answer"],
                "predicted": parse_pope_answer(pope_raw),
            })

        return {
            "id": entry["id"],
            "model": self.model_name,
            "error": None,
            "raw_response": raw,
            "reasoning": reasoning,
            "predicted_answer": predicted,
            "gold_answer": entry["gold_answer"],
            "pope_results": pope_results,
            "category": entry["category"],
            "subcategory": entry["subcategory"],
            "scene_type": entry["scene_type"],
            "difficulty": entry["difficulty"],
            "input_type": entry["input_type"],
            "visual_elements": entry.get("visual_elements", []),
        }
