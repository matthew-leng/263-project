"""Dataset loading and validation utilities."""
import json
from pathlib import Path
from typing import Optional


class DrivingQADataset:
    def __init__(self, dataset_path: str = "data/dataset.json"):
        self.path = Path(dataset_path)
        with open(self.path) as f:
            data = json.load(f)
        self.metadata = data["metadata"]
        self.entries = data["entries"]

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def filter(
        self,
        category: Optional[str] = None,
        subcategory: Optional[str] = None,
        scene_type: Optional[str] = None,
        difficulty: Optional[str] = None,
        input_type: Optional[str] = None,
    ) -> list[dict]:
        result = self.entries
        if category:
            result = [e for e in result if e["category"] == category]
        if subcategory:
            result = [e for e in result if e["subcategory"] == subcategory]
        if scene_type:
            result = [e for e in result if e["scene_type"] == scene_type]
        if difficulty:
            result = [e for e in result if e["difficulty"] == difficulty]
        if input_type:
            result = [e for e in result if e["input_type"] == input_type]
        return result

    def check_images(self) -> dict:
        """Return a summary of which images are present vs missing."""
        present, missing = [], []
        for entry in self.entries:
            for path in entry["image_paths"]:
                if Path(path).exists():
                    present.append(path)
                else:
                    missing.append(path)
        return {
            "total_images": len(present) + len(missing),
            "present": len(present),
            "missing": len(missing),
            "missing_paths": missing[:20],
        }

    def get_by_id(self, entry_id: str) -> Optional[dict]:
        for e in self.entries:
            if e["id"] == entry_id:
                return e
        return None

    def summary(self) -> str:
        cats = {}
        for e in self.entries:
            cats.setdefault(e["category"], 0)
            cats[e["category"]] += 1
        scenes = {}
        for e in self.entries:
            scenes.setdefault(e["scene_type"], 0)
            scenes[e["scene_type"]] += 1
        diffs = {}
        for e in self.entries:
            diffs.setdefault(e["difficulty"], 0)
            diffs[e["difficulty"]] += 1
        lines = [
            f"Dataset: {self.path} ({len(self.entries)} entries)",
            f"  Categories: {cats}",
            f"  Scene types: {scenes}",
            f"  Difficulties: {diffs}",
        ]
        return "\n".join(lines)
