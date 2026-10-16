"""Shared Qwen3-VL engine wrapper (used by O4a/O4c enrichment and S1/S3/S5).

Design rules for reproducibility:
  * greedy decoding by default (temperature 0.0, ``do_sample=False``),
  * bf16 weights on the single CUDA device,
  * a single ``chat()`` entry point that takes text + optional PIL images and
    returns plain text, plus ``chat_json()`` that extracts the first JSON
    object from the response (MLLM outputs are parsed defensively; failures
    return {} and are logged in the per-question trace).

The class loads lazily via ``get_engine()`` so importing me2 modules never
triggers a multi-GB download.
"""

from __future__ import annotations

import os
import json
import threading
from typing import List, Optional, Any

from me2_config import QWEN3_VL_MODEL, QWEN3_VL_REVISION, GEN_TEMPERATURE

_lock = threading.Lock()
_engine: Optional["Qwen3VL"] = None


class Qwen3VL:
    def __init__(self, model_id: str = QWEN3_VL_MODEL, revision: str = QWEN3_VL_REVISION,
                 device: str = "cuda"):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.device = device
        kw: dict = {"torch_dtype": torch.bfloat16}
        if revision:
            kw["revision"] = revision
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, device_map=device, attn_implementation="sdpa", **kw
        )
        self.model.eval()
        print(f"[mllm] loaded {model_id} on {device}")

    # ------------------------------------------------------------------
    def chat(self, text: str, images: Optional[List[Any]] = None,
             max_new_tokens: int = 64, temperature: float = GEN_TEMPERATURE,
             system: Optional[str] = None) -> str:
        """One user turn (optionally with images) -> generated text (greedy)."""
        torch = self.torch
        content: List[dict] = []
        for _ in (images or []):
            content.append({"type": "image"})
        content.append({"type": "text", "text": text})
        messages = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})

        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        do_sample = temperature and temperature > 0.0
        gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
        if do_sample:
            gen_kw["temperature"] = temperature

        def _run(with_images: bool):
            inputs = self.processor(
                text=[prompt], images=(images if with_images else None),
                return_tensors="pt",
            )
            inputs = {k: (v.to(self.device) if hasattr(v, "to") else v)
                      for k, v in inputs.items()}
            with torch.inference_mode():
                out = self.model.generate(**inputs, **gen_kw)
            trimmed = out[:, inputs["input_ids"].shape[1]:]
            return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]

        try:
            return _run(with_images=bool(images))
        except Exception as e:
            if images:  # processor without images fallback (defensive)
                print(f"[mllm][warn] image-path generate failed ({e}); retrying text-only")
                return _run(with_images=False)
            raise

    # ------------------------------------------------------------------
    def chat_json(self, text: str, images: Optional[List[Any]] = None,
                  max_new_tokens: int = 256, temperature: float = 0.0) -> dict:
        """chat() + defensive JSON extraction; {} on parse failure."""
        raw = self.chat(text, images=images, max_new_tokens=max_new_tokens,
                        temperature=temperature)
        try:
            return json.loads(raw)
        except Exception:
            pass
        start = raw.find("{")
        if start >= 0:
            depth = 0
            for i in range(start, len(raw)):
                if raw[i] == "{":
                    depth += 1
                elif raw[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(raw[start:i + 1])
                        except Exception:
                            break
        print(f"[mllm][warn] JSON parse failed for response: {raw[:200]!r}")
        return {}

    def chat_batch(self, texts: List[str], max_new_tokens: int = 256,
                   temperature: float = 0.0) -> List[str]:
        """Batched greedy generation for TEXT-ONLY prompts (O4a auto-batch).

        Determinism: temperature 0 with a config-pinned batch composition
        matches sequential decoding up to padding numerics.
        """
        torch = self.torch
        n = len(texts)
        if n == 0:
            return []
        if n == 1:
            return [self.chat(texts[0], images=None,
                              max_new_tokens=max_new_tokens, temperature=temperature)]
        prompts = []
        for t in texts:
            messages = [{"role": "user", "content": [{"type": "text", "text": t}]}]
            prompts.append(self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False))
        inputs = self.processor(text=prompts, padding=True, padding_side="left",
                                return_tensors="pt").to(self.device)
        do_sample = temperature and temperature > 0.0
        gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample)
        if do_sample:
            gen_kw["temperature"] = temperature
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kw)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)


def get_engine(force_reload: bool = False) -> Qwen3VL:
    """Process-wide singleton engine (loads the model on first call)."""
    global _engine
    with _lock:
        if _engine is None or force_reload:
            _engine = Qwen3VL()
        return _engine
