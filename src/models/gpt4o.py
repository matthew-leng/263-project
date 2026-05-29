"""GPT-4o model wrapper using the OpenAI API."""
import os
import time
from pathlib import Path

from openai import OpenAI, RateLimitError, APIError

from .base import BaseVLM, encode_image


class GPT4oModel(BaseVLM):
    def __init__(self, model_id: str = "gpt-4o", max_retries: int = 3, retry_delay: float = 5.0):
        super().__init__(model_id)
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model_id = model_id
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def query(self, image_paths: list[str], prompt: str) -> str:
        content = []
        for path in image_paths:
            if not Path(path).exists():
                continue
            ext = Path(path).suffix.lower().lstrip(".")
            mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
            b64 = encode_image(path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"},
            })
        content.append({"type": "text", "text": prompt})

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[{"role": "user", "content": content}],
                    max_tokens=1024,
                    temperature=0.0,
                )
                return response.choices[0].message.content or ""
            except RateLimitError:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise
            except APIError as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    raise RuntimeError(f"GPT-4o API error after {self.max_retries} attempts: {e}") from e
        return ""


class GPT4oMiniJudge:
    """Lightweight GPT-4o-mini used as an LLM judge for metric scoring."""

    def __init__(self):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model_id = "gpt-4o-mini"

    def judge(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=256,
            temperature=0.0,
        )
        return response.choices[0].message.content or ""
