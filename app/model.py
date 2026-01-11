import asyncio
import re
import time
from typing import Any, Dict, Optional, Tuple

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def resolve_device() -> str:
    """Select the best available torch device in a cross-platform way."""

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_torch_dtype(device: str, dtype_override: Optional[str]) -> torch.dtype:
    """Resolve torch dtype from env override or device defaults."""

    if dtype_override == "bf16":
        return torch.bfloat16
    if dtype_override == "fp16":
        return torch.float16
    if dtype_override == "fp32":
        return torch.float32

    if device == "cuda":
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


class SmolVlmCaptioner:
    """SmolVLM-0.6B-Cap wrapper for image captioning."""

    def __init__(
        self,
        model_id: str,
        max_new_tokens: int,
        default_prompt: str,
        concurrency: int,
        dtype_override: Optional[str] = None,
    ) -> None:
        """Create a captioner with lazy model loading."""

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.default_prompt = default_prompt
        self.concurrency = max(1, concurrency)
        self.device = resolve_device()
        self.torch_dtype = resolve_torch_dtype(self.device, dtype_override)

        self._processor: Optional[AutoProcessor] = None
        self._model: Optional[AutoModelForImageTextToText] = None
        self._semaphore = asyncio.Semaphore(self.concurrency)

    @property
    def processor(self) -> AutoProcessor:
        """Return an initialized processor."""

        if self._processor is None:
            raise RuntimeError("processor is not loaded")
        return self._processor

    @property
    def model(self) -> AutoModelForImageTextToText:
        """Return an initialized model."""

        if self._model is None:
            raise RuntimeError("model is not loaded")
        return self._model

    def load(self) -> None:
        """Load model and processor into memory."""

        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=self.torch_dtype,
            trust_remote_code=True,
        )
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        )
        self._model.to(self.device)
        self._model.eval()

    def _build_prompt(self, prompt: str | None) -> str:
        """Build final prompt string for chat template."""

        return (prompt or "").strip() or self.default_prompt

    def _apply_language_instruction(self, prompt: str, lang: Optional[str]) -> str:
        """Optionally prefix the prompt with a language instruction."""

        if lang is None:
            return prompt

        normalized = lang.strip().lower()
        if normalized in {"zh", "zh-cn", "cn", "chinese"}:
            if "中文" in prompt:
                return prompt
            return "请用中文回答，只输出中文。\n" + prompt

        if normalized in {"en", "en-us", "english"}:
            if "中文" in prompt or "只输出中文" in prompt:
                prompt = "Please describe this image."
            if "English" in prompt or "英文" in prompt:
                return prompt
            return "Please answer in English only.\n" + prompt

        return prompt

    def _to_device(self, inputs: dict) -> dict:
        """Move tensor inputs to the selected device."""

        moved: Dict = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value
        return moved

    def _analyze_repetition(self, text: str) -> Dict[str, Any]:
        """Compute lightweight repetition indicators for small-model outputs."""

        cleaned = " ".join((text or "").strip().split())
        tokens = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+|[^\s]", cleaned)
        longest_run = 1
        current_run = 1
        for i in range(1, len(tokens)):
            if tokens[i] == tokens[i - 1]:
                current_run += 1
                longest_run = max(longest_run, current_run)
            else:
                current_run = 1

        unique_ratio = (len(set(tokens)) / len(tokens)) if tokens else 1.0

        def ngram_repeat_rate(n: int) -> float:
            if len(tokens) < 2 * n:
                return 0.0
            ngrams = [tuple(tokens[i : i + n]) for i in range(0, len(tokens) - n + 1)]
            if not ngrams:
                return 0.0
            unique = len(set(ngrams))
            return max(0.0, 1.0 - (unique / len(ngrams)))

        return {
            "cleaned_length": len(cleaned),
            "token_count": len(tokens),
            "unique_token_ratio": round(unique_ratio, 4),
            "longest_consecutive_token_run": int(longest_run),
            "repeat_rate_2gram": round(ngram_repeat_rate(2), 4),
            "repeat_rate_3gram": round(ngram_repeat_rate(3), 4),
        }

    def _postprocess_caption(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """Postprocess model output and report how much repetition was reduced."""

        cleaned = " ".join((text or "").strip().split())
        if not cleaned:
            return "", {"removed_duplicate_sentences": 0, "trimmed_pattern": None, "chars_removed": 0}

        original = cleaned
        trimmed_pattern: Optional[str] = None

        if len(cleaned) % 2 == 0:
            half = len(cleaned) // 2
            if cleaned[:half] == cleaned[half:]:
                cleaned = cleaned[:half].strip()
                trimmed_pattern = "repeat_x2"

        if len(cleaned) % 3 == 0:
            third = len(cleaned) // 3
            if cleaned[:third] == cleaned[third : 2 * third] == cleaned[2 * third :]:
                cleaned = cleaned[:third].strip()
                trimmed_pattern = "repeat_x3"

        pieces = re.split(r"([。！？.!?])", cleaned)
        merged = []
        removed_duplicate_sentences = 0
        for i in range(0, len(pieces), 2):
            sentence = pieces[i].strip()
            punct = pieces[i + 1] if i + 1 < len(pieces) else ""
            if not sentence:
                continue
            current = sentence + punct
            if merged and merged[-1] == current:
                removed_duplicate_sentences += 1
                continue
            merged.append(current)

        out = "".join(merged).strip()
        out = re.sub(r"([.!?])(?=[A-Za-z])", r"\1 ", out)
        out = re.sub(r"([,;:])(?=[A-Za-z])", r"\1 ", out)
        out = out.strip()

        stats: Dict[str, Any] = {
            "removed_duplicate_sentences": int(removed_duplicate_sentences),
            "trimmed_pattern": trimmed_pattern,
            "chars_removed": int(max(0, len(original) - len(out))),
        }
        return out, stats

    def _should_retry(self, repetition: Dict[str, Any]) -> bool:
        """Decide whether to retry generation with stronger anti-repeat settings."""

        if repetition.get("longest_consecutive_token_run", 1) >= 8:
            return True
        if repetition.get("repeat_rate_3gram", 0.0) >= 0.35:
            return True
        if repetition.get("unique_token_ratio", 1.0) <= 0.45 and repetition.get("token_count", 0) >= 30:
            return True
        return False

    def _generate_once(
        self,
        inputs: dict,
        max_new_tokens: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        do_sample: bool,
        temperature: Optional[float],
        top_p: Optional[float],
        min_new_tokens: Optional[int],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run one forward generation and return output ids and timing stats."""

        started = time.perf_counter()
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "repetition_penalty": float(repetition_penalty),
            "no_repeat_ngram_size": int(no_repeat_ngram_size),
            "use_cache": True,
        }
        if min_new_tokens is not None:
            gen_kwargs["min_new_tokens"] = int(min_new_tokens)
        if do_sample:
            if temperature is not None:
                gen_kwargs["temperature"] = float(temperature)
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                **gen_kwargs,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return outputs, {"generate_ms": round(elapsed_ms, 3)}

    async def caption(
        self,
        image: Image.Image,
        prompt: Optional[str],
        max_new_tokens: Optional[int],
        lang: Optional[str] = None,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        min_new_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Generate a caption for the given image."""

        async with self._semaphore:
            t0 = time.perf_counter()
            prompt_text = self._build_prompt(prompt)
            prompt_text = self._apply_language_instruction(prompt_text, lang)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]

            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            t_template_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            inputs = self.processor(text=text, images=[image], return_tensors="pt")
            inputs = self._to_device(inputs)

            t_preprocess_ms = (time.perf_counter() - t1) * 1000.0

            effective_max_new_tokens = max_new_tokens or self.max_new_tokens

            input_len = int(inputs["input_ids"].shape[1])

            outputs, gen_stats = self._generate_once(
                inputs,
                max_new_tokens=int(effective_max_new_tokens),
                repetition_penalty=1.05,
                no_repeat_ngram_size=3,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                min_new_tokens=min_new_tokens,
            )

            generated_ids = outputs[0][input_len:]
            decoded = self.processor.decode(generated_ids, skip_special_tokens=True)

            repetition_before = self._analyze_repetition(decoded)
            retries = 0

            if self._should_retry(repetition_before):
                retries = 1
                outputs2, gen_stats2 = self._generate_once(
                    inputs,
                    max_new_tokens=int(effective_max_new_tokens),
                    repetition_penalty=1.12,
                    no_repeat_ngram_size=4,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    min_new_tokens=min_new_tokens,
                )
                generated_ids2 = outputs2[0][input_len:]
                decoded2 = self.processor.decode(generated_ids2, skip_special_tokens=True)
                repetition_candidate = self._analyze_repetition(decoded2)

                score1 = float(repetition_before.get("repeat_rate_3gram", 0.0)) + float(
                    1.0 - repetition_before.get("unique_token_ratio", 1.0)
                )
                score2 = float(repetition_candidate.get("repeat_rate_3gram", 0.0)) + float(
                    1.0 - repetition_candidate.get("unique_token_ratio", 1.0)
                )
                if score2 <= score1:
                    outputs = outputs2
                    decoded = decoded2
                    repetition_before = repetition_candidate
                    gen_stats = {
                        "generate_ms": round(float(gen_stats.get("generate_ms", 0.0)) + float(gen_stats2.get("generate_ms", 0.0)), 3)
                    }

            t2 = time.perf_counter()
            final_text, post_stats = self._postprocess_caption(decoded)
            t_post_ms = (time.perf_counter() - t2) * 1000.0

            completion_tokens = int(outputs[0].shape[0] - input_len)
            prompt_tokens = int(input_len)
            total_tokens = int(prompt_tokens + completion_tokens)
            gen_ms = float(gen_stats.get("generate_ms", 0.0))
            tokens_per_second = (completion_tokens / (gen_ms / 1000.0)) if gen_ms > 0 else None

            stats: Dict[str, Any] = {
                "device": self.device,
                "dtype": str(self.torch_dtype).replace("torch.", ""),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "retries": int(retries),
                "timing_ms": {
                    "chat_template": round(t_template_ms, 3),
                    "preprocess": round(t_preprocess_ms, 3),
                    "generate": round(gen_ms, 3),
                    "postprocess": round(t_post_ms, 3),
                    "total": round((time.perf_counter() - t0) * 1000.0, 3),
                },
                "throughput": {
                    "completion_tokens_per_second": round(tokens_per_second, 3) if tokens_per_second is not None else None
                },
                "repetition": repetition_before,
                "dedup": post_stats,
            }
            return final_text, stats
