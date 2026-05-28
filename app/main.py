import base64
import binascii
import io
import os
import threading
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

from .locate_worker import get_worker, health_payload, resize_for_budget


APP_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(APP_DIR, "static")
SESSION_STATES: dict[str, dict] = {}
SESSION_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()

app = FastAPI(title="LocateAnything Camera Test")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PredictRequest(BaseModel):
    image: str = Field(..., description="Data URL or base64 encoded image")
    prompt: str = Field(..., min_length=1, max_length=4000)
    task: Literal["custom", "detect", "ground_single", "ground_multi", "text", "text_all", "gui_box", "gui_point", "point"] = "custom"
    generation_mode: Literal["fast", "hybrid", "slow"] | None = None
    max_new_tokens: int | None = Field(default=None, ge=32, le=8192)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_image_edge: int | None = Field(default=None, ge=256, le=2560)
    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    publish_session: bool = False


def build_prompt(task: str, prompt: str) -> str:
    clean = prompt.strip()
    if task == "detect":
        categories = "</c>".join(part.strip() for part in clean.split(",") if part.strip())
        return f"Locate all the instances that matches the following description: {categories}."
    if task == "ground_single":
        return f"Locate a single instance that matches the following description: {clean}."
    if task == "ground_multi":
        return f"Locate all the instances that match the following description: {clean}."
    if task == "text":
        return f"Please locate the text referred as {clean}."
    if task == "text_all":
        return "Detect all the text in box format."
    if task == "gui_box":
        return f"Locate the region that matches the following description: {clean}."
    if task in {"gui_point", "point"}:
        return f"Point to: {clean}."
    return clean


def decode_image(image_value: str) -> Image.Image:
    _, separator, payload = image_value.partition(",")
    if image_value.startswith("data:") and separator:
        image_value = payload
    try:
        raw = base64.b64decode(image_value, validate=True)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except (binascii.Error, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image payload") from exc


def encode_image(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=86, optimize=True)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def normalize_session_id(session_id: str) -> str:
    normalized = "".join(char for char in session_id.strip() if char.isalnum() or char in {"-", "_"})
    if not normalized:
        raise HTTPException(status_code=400, detail="Invalid session id")
    return normalized[:64]


@app.get("/")
def index() -> RedirectResponse:
    return RedirectResponse(url="/static/index.html")


@app.get("/health")
def health() -> dict:
    return health_payload()


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict:
    image = decode_image(request.image)
    max_edge = request.max_image_edge or int(os.getenv("MAX_IMAGE_EDGE", "960"))
    image = resize_for_budget(image, max_edge)
    question = build_prompt(request.task, request.prompt)

    worker = get_worker()
    with INFERENCE_LOCK:
        result = worker.predict(
            image=image,
            question=question,
            generation_mode=request.generation_mode or os.getenv("GENERATION_MODE", "hybrid"),
            max_new_tokens=request.max_new_tokens or int(os.getenv("MAX_NEW_TOKENS", "1024")),
            temperature=request.temperature if request.temperature is not None else float(os.getenv("TEMPERATURE", "0.2")),
        )
        worker.clear_cuda_cache()
    response = {
        "answer": result.answer,
        "boxes": result.boxes,
        "points": result.points,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "frame": encode_image(image),
        "prompt": question,
        "stats": result.stats,
        "timestamp": time.time(),
    }
    if request.publish_session and request.session_id:
        session_id = normalize_session_id(request.session_id)
        with SESSION_LOCK:
            previous = SESSION_STATES.get(session_id, {})
            response["sequence"] = int(previous.get("sequence", 0)) + 1
            SESSION_STATES[session_id] = response
    return response


@app.get("/api/session/{session_id}/latest")
def latest_session(session_id: str) -> dict:
    normalized = normalize_session_id(session_id)
    with SESSION_LOCK:
        state = SESSION_STATES.get(normalized)
    if state is None:
        raise HTTPException(status_code=404, detail="Session has no frames yet")
    return state
