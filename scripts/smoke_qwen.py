#!/usr/bin/env python3
"""Smoke test: load Qwen2-VL and run one real frame through the eval prompt."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import DrivingQADataset
from src.models.base import build_prompt
from src.models.qwen2vl import Qwen2VLModel

ds = DrivingQADataset("data/dataset.json")
e = ds.get_by_id("S001")
print("entry:", e["id"], "images:", e["image_paths"])
t0 = time.time()
m = Qwen2VLModel()
prompt = build_prompt(e)
out = m.query([p for p in e["image_paths"] if Path(p).exists()], prompt)
print(f"\n=== Qwen2-VL output ({time.time()-t0:.1f}s incl. load) ===")
print(out)
print("=== END ===")
