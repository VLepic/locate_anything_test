import gc
import os
import re
import threading
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer


BOX_PATTERNS = (
    re.compile(r"<box>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*</box>"),
    re.compile(r"<box>\s*(\d+)\s*[, ]\s*(\d+)\s*[, ]\s*(\d+)\s*[, ]\s*(\d+)\s*</box>"),
)
POINT_PATTERNS = (
    re.compile(r"<box>\s*<(\d+)>\s*<(\d+)>\s*</box>"),
    re.compile(r"<box>\s*(\d+)\s*[, ]\s*(\d+)\s*</box>"),
)


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def resolve_dtype(name: str) -> torch.dtype:
    normalized = name.lower().replace("torch.", "")
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported MODEL_DTYPE={name!r}. Use bfloat16, float16, or float32.")


def resize_for_budget(image: Image.Image, max_edge: int) -> Image.Image:
    if max_edge <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return image
    scale = max_edge / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


@dataclass
class PredictionResult:
    answer: str
    boxes: list[dict[str, float]]
    points: list[dict[str, float]]
    image_width: int
    image_height: int
    stats: Any | None = None


class LocateAnythingWorker:
    def __init__(self) -> None:
        self.model_id = os.getenv("MODEL_ID", "nvidia/LocateAnything-3B")
        self.device = os.getenv("MODEL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = resolve_dtype(os.getenv("MODEL_DTYPE", "bfloat16"))
        if self.device == "cpu":
            self.dtype = torch.float32

        token = os.getenv("HF_TOKEN") or None
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            token=token,
        )
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            token=token,
        )
        self.model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            trust_remote_code=True,
            token=token,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        question: str,
        generation_mode: str,
        max_new_tokens: int,
        temperature: float,
        verbose: bool = False,
    ) -> PredictionResult:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb_image},
                    {"type": "text", "text": question},
                ],
            }
        ]
        text = self.processor.py_apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=images,
            videos=videos,
            return_tensors="pt",
        ).to(self.device)

        generate_kwargs = {
            "pixel_values": inputs["pixel_values"].to(self.dtype),
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "image_grid_hws": inputs.get("image_grid_hws", None),
            "tokenizer": self.tokenizer,
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "generation_mode": generation_mode,
            "temperature": temperature,
            "do_sample": temperature > 0,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
            "verbose": verbose,
        }
        response = self.model.generate(**generate_kwargs)
        answer, stats = self._normalize_response(response)
        return PredictionResult(
            answer=answer,
            boxes=parse_boxes(answer, width, height),
            points=parse_points(answer, width, height),
            image_width=width,
            image_height=height,
            stats=stats,
        )

    def clear_cuda_cache(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _normalize_response(self, response: Any) -> tuple[str, Any | None]:
        stats = None
        answer = response
        if isinstance(response, tuple):
            answer = response[0]
            if len(response) >= 3:
                stats = json_safe(response[2])
        if isinstance(answer, list) and answer:
            answer = answer[0]
        if torch.is_tensor(answer):
            answer = self.tokenizer.decode(answer[0], skip_special_tokens=False)
        return str(answer), stats


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value)


def parse_boxes(answer: str, image_width: int, image_height: int) -> list[dict[str, float]]:
    boxes: list[dict[str, float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for pattern in BOX_PATTERNS:
        for match in pattern.finditer(answer):
            coords = tuple(int(group) for group in match.groups())
            if coords in seen:
                continue
            seen.add(coords)
            x1, y1, x2, y2 = coords
            boxes.append(
                {
                    "x1": x1 / 1000 * image_width,
                    "y1": y1 / 1000 * image_height,
                    "x2": x2 / 1000 * image_width,
                    "y2": y2 / 1000 * image_height,
                }
            )
    return boxes


def parse_points(answer: str, image_width: int, image_height: int) -> list[dict[str, float]]:
    points: list[dict[str, float]] = []
    seen: set[tuple[int, int]] = set()
    for pattern in POINT_PATTERNS:
        for match in pattern.finditer(answer):
            coords = tuple(int(group) for group in match.groups())
            if coords in seen:
                continue
            seen.add(coords)
            x, y = coords
            points.append({"x": x / 1000 * image_width, "y": y / 1000 * image_height})
    return points


_worker: LocateAnythingWorker | None = None
_worker_lock = threading.Lock()


def get_worker() -> LocateAnythingWorker:
    global _worker
    if _worker is None:
        with _worker_lock:
            if _worker is None:
                _worker = LocateAnythingWorker()
    return _worker


def health_payload() -> dict[str, Any]:
    gpu_name = None
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
    return {
        "ok": True,
        "model_loaded": _worker is not None,
        "cuda_available": cuda_available,
        "gpu": gpu_name,
        "model_id": os.getenv("MODEL_ID", "nvidia/LocateAnything-3B"),
    }
