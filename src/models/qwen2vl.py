"""Qwen2-VL model wrapper using HuggingFace Transformers."""
from pathlib import Path

from .base import BaseVLM

_MODEL_LOADED = False
_model = None
_processor = None


def _load_model(model_id: str):
    global _MODEL_LOADED, _model, _processor
    if _MODEL_LOADED:
        return _model, _processor

    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

    print(f"Loading {model_id}... (this may take a few minutes on first run)")
    _model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
    )
    _processor = AutoProcessor.from_pretrained(model_id)
    _MODEL_LOADED = True
    print("Model loaded.")
    return _model, _processor


class Qwen2VLModel(BaseVLM):
    def __init__(self, model_id: str = "Qwen/Qwen2-VL-7B-Instruct", max_new_tokens: int = 1024):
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
        from qwen_vl_utils import process_vision_info
        from PIL import Image

        messages_content = []
        for path in image_paths:
            if not Path(path).exists():
                continue
            messages_content.append({
                "type": "image",
                "image": str(Path(path).resolve()),
            })
        messages_content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": messages_content}]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        import torch
        inputs = inputs.to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)
        ]
        return self._processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
