"""Qwen3-VL (MoE) model wrapper using HuggingFace Transformers.

Tested with Qwen/Qwen3-VL-30B-A3B-Instruct (30B total / 3B active MoE).
Uses the generic AutoModelForImageTextToText path so it works across recent
transformers versions without hard-coding the model class.
"""
from pathlib import Path

from .base import BaseVLM

_CACHE = {}


def _load_model(model_id: str):
    if model_id in _CACHE:
        return _CACHE[model_id]
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import Qwen3VLMoeForConditionalGeneration as _Cls
    except Exception:
        try:
            from transformers import Qwen3VLForConditionalGeneration as _Cls
        except Exception:
            from transformers import AutoModelForImageTextToText as _Cls

    print(f"Loading {model_id} via {_Cls.__name__} ...")
    # NOTE: transformers auto-selects the "grouped_mm" MoE kernel, but torch._grouped_mm
    # only supports CUDA compute capability 9.0 (Hopper). On Blackwell (cc 10.0) it raises.
    # Force the "batched_mm" path (plain batched linears) which runs on any GPU.
    # "grouped_mm" crashes on Blackwell (kernel wants cc==9.0); "batched_mm" OOMs (gathers
    # per-token expert weights). "eager" = the model's per-expert loop: low-memory + portable.
    load_kwargs = dict(dtype="auto", device_map="auto")
    try:
        model = _Cls.from_pretrained(model_id, experts_implementation="eager", **load_kwargs)
    except TypeError:
        model = _Cls.from_pretrained(model_id, **load_kwargs)
        try:
            model.config._experts_implementation = "eager"
        except Exception:
            pass
    processor = AutoProcessor.from_pretrained(model_id)
    model.eval()
    _CACHE[model_id] = (model, processor)
    print("Model loaded.")
    return model, processor


class Qwen3VLModel(BaseVLM):
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-30B-A3B-Instruct", max_new_tokens: int = 1024):
        super().__init__(model_id)
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is None:
            self._model, self._processor = _load_model(self.model_id)

    def query(self, image_paths: list[str], prompt: str) -> str:
        self._ensure_loaded()
        import torch

        content = []
        for path in image_paths:
            if not Path(path).exists():
                continue
            content.append({"type": "image", "image": str(Path(path).resolve())})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
        return self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
