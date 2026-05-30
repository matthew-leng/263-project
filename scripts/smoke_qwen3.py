#!/usr/bin/env python3
"""Smoke test: load Qwen3-VL-30B-A3B and run one real frame through the eval prompt."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import DrivingQADataset
from src.models.base import build_prompt
from src.models.qwen3vl import Qwen3VLModel

ds = DrivingQADataset("data/dataset.json")
e = ds.get_by_id("S001")
print("entry:", e["id"], "images:", e["image_paths"])
t0 = time.time()
m = Qwen3VLModel()
out = m.query([p for p in e["image_paths"] if Path(p).exists()], build_prompt(e))
print(f"\n=== Qwen3-VL output ({time.time()-t0:.1f}s incl. load) ===")
print(out)
print("=== END ===")
