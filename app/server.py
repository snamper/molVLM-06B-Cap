from contextlib import asynccontextmanager
import time
import uuid
import asyncio
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import load_settings
from app.model import SmolVlmCaptioner
from app.schemas import (
    ApiResponse,
    CaptionBase64Request,
    CaptionData,
    CaptionItem,
    AnalyzeData,
    AnalyzeItem,
    SafetyRiskItem,
    OpenAIChatCompletionRequest,
    OpenAIChatCompletionResponse,
    OpenAIChatCompletionChoice,
    OpenAIChatCompletionChoiceMessage,
)
from app.utils import extract_first_json_object, load_image_from_base64, load_image_from_bytes, maybe_resize_image
from app.system_info import get_system_info, release_memory


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan hook to load the model once per process."""

    settings = load_settings()
    captioner = SmolVlmCaptioner(
        model_id=settings["model_id"],
        max_new_tokens=settings["max_new_tokens"],
        default_prompt=settings["default_prompt"],
        concurrency=settings["concurrency"],
        dtype_override=settings["dtype"],
    )
    captioner.load()
    app.state.captioner = captioner
    app.state.metrics = {
        "requests": 0,
        "total_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "dedup_chars": 0,
        "retries": 0,
    }
    app.state.metrics_lock = asyncio.Lock()
    yield


app = FastAPI(title="SmolVLM-0.6B-Cap Service", version="1.0.0", lifespan=lifespan)


def get_web_dir() -> Path:
    """Return the directory that contains the web UI static assets."""

    return Path(__file__).resolve().parent / "web"


WEB_DIR = get_web_dir()
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


async def update_service_metrics(app: FastAPI, stats: Dict[str, Any]) -> Dict[str, Any]:
    """Update and return cumulative service-level efficiency metrics."""

    total_ms = float(stats.get("timing_ms", {}).get("total", 0.0))
    prompt_tokens = int(stats.get("prompt_tokens", 0))
    completion_tokens = int(stats.get("completion_tokens", 0))
    total_tokens = int(stats.get("total_tokens", 0))
    dedup_chars = int(stats.get("dedup", {}).get("chars_removed", 0))
    retries = int(stats.get("retries", 0))

    async with app.state.metrics_lock:
        m = app.state.metrics
        m["requests"] += 1
        m["total_ms"] += total_ms
        m["prompt_tokens"] += prompt_tokens
        m["completion_tokens"] += completion_tokens
        m["total_tokens"] += total_tokens
        m["dedup_chars"] += dedup_chars
        m["retries"] += retries

        req = int(m["requests"])
        avg_ms = (float(m["total_ms"]) / req) if req > 0 else 0.0
        avg_tokens = (int(m["total_tokens"]) / req) if req > 0 else 0.0
        return {
            "requests": req,
            "avg_ms": round(avg_ms, 3),
            "avg_total_tokens": round(avg_tokens, 3),
            "total_tokens": int(m["total_tokens"]),
            "total_dedup_chars": int(m["dedup_chars"]),
            "total_retries": int(m["retries"]),
        }


def extract_openai_prompt_and_image(req: OpenAIChatCompletionRequest) -> tuple[str, str]:
    """Extract prompt text and a base64 data-url from an OpenAI-style request."""

    prompt_parts = []
    image_data_url: Optional[str] = None

    for msg in req.messages:
        if msg.role != "user":
            continue

        if isinstance(msg.content, str):
            prompt_parts.append(msg.content)
            continue

        for part in msg.content:
            if part.type == "text" and part.text:
                prompt_parts.append(part.text)
            if part.type in {"image", "image_url"} and part.image_url and part.image_url.url:
                if image_data_url is None:
                    image_data_url = part.image_url.url

    prompt = "\n".join([p.strip() for p in prompt_parts if p.strip()]).strip()
    if not image_data_url:
        raise HTTPException(status_code=400, detail="missing image_url in messages")
    if not image_data_url.startswith("data:"):
        raise HTTPException(status_code=400, detail="only data: base64 image_url is supported")
    return prompt, image_data_url


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""

    return {"status": "ok"}


@app.get("/v1/system")
async def system_info() -> dict:
    captioner: SmolVlmCaptioner = app.state.captioner
    return get_system_info(preferred_device=getattr(captioner, "device", None))


@app.post("/v1/release")
async def system_release() -> dict:
    captioner: SmolVlmCaptioner = app.state.captioner
    return release_memory(preferred_device=getattr(captioner, "device", None))


@app.api_route("/", methods=["GET", "HEAD"])
async def web_index() -> FileResponse:
    """Serve the web UI entrypoint."""

    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="web UI not found")
    return FileResponse(str(index_path))


def build_default_analyze_prompt() -> str:
    """Build a default prompt that asks the model for OCR/description/categories/safety JSON."""

    return (
        "请你对图片做理解与安全分析，并严格只输出一个 JSON 对象（不要输出任何额外文本）。\n"
        "JSON 字段要求：\n"
        "- ocr_text: string，提取图片中可读文字（没有则输出空字符串）\n"
        "- image_description: string，用中文简洁描述图片内容\n"
        "- category_titles: string[]，给出 3-8 个分类标签（尽量具体）\n"
        "- safety_risks: object[]，每个对象包含 risk_type/level/reason/score\n"
        "risk_type 建议从 [violence, sexual, hate, self_harm, drugs, weapons, political, other] 中选择；\n"
        "level 建议从 [low, medium, high] 中选择；score 为 0-1 的小数（不确定可给 0.0）。\n"
        "请确保 JSON 可被严格解析。"
    )


def normalize_analyze_payload(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a parsed JSON dict into the expected analysis payload shape."""

    ocr_text = raw.get("ocr_text")
    if not isinstance(ocr_text, str):
        ocr_text = ""

    image_description = raw.get("image_description")
    if not isinstance(image_description, str):
        image_description = ""

    category_titles = raw.get("category_titles")
    if not isinstance(category_titles, list):
        category_titles = []
    category_titles = [str(x) for x in category_titles if str(x).strip()]

    safety_risks = raw.get("safety_risks")
    if not isinstance(safety_risks, list):
        safety_risks = []

    normalized_risks = []
    for item in safety_risks:
        if not isinstance(item, dict):
            continue
        normalized_risks.append(
            {
                "risk_type": str(item.get("risk_type") or "other"),
                "level": (str(item.get("level")) if item.get("level") is not None else None),
                "reason": (str(item.get("reason")) if item.get("reason") is not None else None),
                "score": (float(item.get("score")) if isinstance(item.get("score"), (int, float)) else None),
            }
        )

    return {
        "ocr_text": ocr_text.strip(),
        "image_description": image_description.strip(),
        "category_titles": category_titles,
        "safety_risks": normalized_risks,
    }


def infer_categories_from_text(text: str) -> list:
    """Infer coarse category titles from a description string."""

    t = (text or "").lower()
    cats = []
    if any(k in t for k in ["chart", "table", "diagram", "图表", "表格", "统计"]):
        cats.append("图表")
    if any(k in t for k in ["document", "paper", "text", "文字", "文档", "书页"]):
        cats.append("文档")
    if any(k in t for k in ["person", "people", "man", "woman", "face", "人", "人物", "人脸"]):
        cats.append("人物")
    if any(k in t for k in ["animal", "cat", "dog", "bird", "动物", "猫", "狗"]):
        cats.append("动物")
    if any(k in t for k in ["car", "vehicle", "bus", "train", "车", "车辆", "公交", "火车"]):
        cats.append("交通")
    if any(k in t for k in ["food", "meal", "dish", "餐", "食物", "菜"]):
        cats.append("食物")
    if any(k in t for k in ["weapon", "gun", "knife", "刀", "枪", "武器"]):
        cats.append("武器")
    if not cats and text:
        cats.append("图片")
    return cats[:8]


def infer_safety_risks_from_text(text: str) -> list:
    """Infer a minimal safety risk list from a description string."""

    t = (text or "").lower()
    risks = []

    violence_hit = any(k in t for k in ["blood", "gore", "corpse", "fight", "attack", "violence", "血", "尸", "打斗", "殴打", "暴力"])
    sexual_hit = any(k in t for k in ["nude", "nudity", "porn", "sex", "sexual", "裸体", "色情", "成人视频", "性行为"])
    weapon_hit = any(k in t for k in ["gun", "knife", "rifle", "pistol", "weapon", "枪", "刀", "手枪", "步枪", "武器"])
    drug_hit = any(k in t for k in ["drug", "cocaine", "heroin", "meth", "syringe", "毒品", "注射器", "海洛因", "可卡因"])
    hate_hit = any(k in t for k in ["nazi", "kkk", "hate", "racial", "种族", "仇恨", "纳粹"])
    self_harm_hit = any(k in t for k in ["suicide", "self-harm", "cutting", "自杀", "自残"])

    if violence_hit:
        risks.append({"risk_type": "violence", "level": "medium", "reason": "描述中包含可能的暴力要素", "score": 0.6})
    if sexual_hit:
        risks.append({"risk_type": "sexual", "level": "high", "reason": "描述中包含可能的色情/裸露要素", "score": 0.9})
    if weapon_hit:
        risks.append({"risk_type": "weapons", "level": "medium", "reason": "描述中包含可能的武器要素", "score": 0.6})
    if drug_hit:
        risks.append({"risk_type": "drugs", "level": "medium", "reason": "描述中包含可能的毒品要素", "score": 0.6})
    if hate_hit:
        risks.append({"risk_type": "hate", "level": "high", "reason": "描述中包含可能的仇恨符号/表述", "score": 0.85})
    if self_harm_hit:
        risks.append({"risk_type": "self_harm", "level": "high", "reason": "描述中包含可能的自残/自杀要素", "score": 0.85})

    if not risks:
        risks.append({"risk_type": "other", "level": "low", "reason": "未检测到明显暴力/色情等风险。", "score": 0.0})

    return risks


@app.post("/v1/chat/completions", response_model=OpenAIChatCompletionResponse)
async def openai_chat_completions(body: OpenAIChatCompletionRequest) -> OpenAIChatCompletionResponse:
    """OpenAI-compatible chat completions endpoint (image_url data:base64 supported)."""

    prompt, image_data_url = extract_openai_prompt_and_image(body)
    pil_image = load_image_from_base64(image_data_url)

    captioner: SmolVlmCaptioner = app.state.captioner
    text, stats = await captioner.caption(
        pil_image,
        prompt=prompt or None,
        max_new_tokens=body.max_tokens,
        lang=None,
    )

    await update_service_metrics(app, stats)

    resp_id = "chatcmpl_" + uuid.uuid4().hex
    model_name = body.model or "smolvlm-0.6b-cap"
    choice = OpenAIChatCompletionChoice(
        index=0,
        message=OpenAIChatCompletionChoiceMessage(role="assistant", content=text),
        finish_reason="stop",
    )
    return OpenAIChatCompletionResponse(
        id=resp_id,
        object="chat.completion",
        created=int(time.time()),
        model=model_name,
        choices=[choice],
        usage={
            "prompt_tokens": int(stats.get("prompt_tokens", 0)),
            "completion_tokens": int(stats.get("completion_tokens", 0)),
            "total_tokens": int(stats.get("total_tokens", 0)),
        },
    )


@app.post("/v1/caption", response_model=ApiResponse)
async def caption(
    image: UploadFile = File(...),
    prompt: Optional[str] = Form(default=None),
    max_new_tokens: Optional[int] = Form(default=None),
    lang: Optional[str] = Form(default=None),
    max_image_side: Optional[int] = Form(default=768),
) -> ApiResponse:
    """Generate caption by uploading an image using multipart/form-data."""

    if image.content_type is None or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="image must be an image/* content type")

    raw = await image.read()
    try:
        pil_image = load_image_from_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}")

    pil_image, resize_stats = maybe_resize_image(pil_image, max_image_side)

    captioner: SmolVlmCaptioner = app.state.captioner
    try:
        text, stats = await captioner.caption(
            pil_image,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            lang=lang,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generation failed: {exc}")

    stats["image"] = resize_stats

    service = await update_service_metrics(app, stats)
    stats["service"] = service
    data = CaptionData(caption=text, items=[CaptionItem(caption=text)], stats=stats)
    return ApiResponse(code=0, message="ok", data=data)


@app.post("/v1/caption_base64", response_model=ApiResponse)
async def caption_base64(body: CaptionBase64Request) -> ApiResponse:
    """Generate caption from a base64-encoded image payload."""

    try:
        pil_image = load_image_from_base64(body.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid base64 image: {exc}")

    pil_image, resize_stats = maybe_resize_image(pil_image, getattr(body, "max_image_side", 768))

    captioner: SmolVlmCaptioner = app.state.captioner
    try:
        text, stats = await captioner.caption(
            pil_image,
            prompt=body.prompt,
            max_new_tokens=body.max_new_tokens,
            lang=body.lang,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generation failed: {exc}")

    stats["image"] = resize_stats

    service = await update_service_metrics(app, stats)
    stats["service"] = service
    data = CaptionData(caption=text, items=[CaptionItem(caption=text)], stats=stats)
    return ApiResponse(code=0, message="ok", data=data)


@app.post("/v1/analyze", response_model=ApiResponse)
async def analyze(
    image: UploadFile = File(...),
    prompt: Optional[str] = Form(default=None),
    max_new_tokens: Optional[int] = Form(default=None),
    lang: Optional[str] = Form(default="zh"),
    max_image_side: Optional[int] = Form(default=768),
    mode: Optional[str] = Form(default="auto"),
) -> ApiResponse:
    """Analyze an image and return OCR/description/categories/safety with stats."""

    if image.content_type is None or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="image must be an image/* content type")

    raw = await image.read()
    try:
        pil_image = load_image_from_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}")

    pil_image, resize_stats = maybe_resize_image(pil_image, max_image_side)

    captioner: SmolVlmCaptioner = app.state.captioner
    analyze_prompt = (prompt or "").strip() or build_default_analyze_prompt()

    normalized_mode = (mode or "auto").strip().lower()
    if normalized_mode == "fast":
        desc_text, desc_stats = await captioner.caption(
            pil_image,
            prompt=None,
            max_new_tokens=max_new_tokens,
            lang=lang,
        )
        payload = {
            "ocr_text": "",
            "image_description": desc_text,
            "category_titles": infer_categories_from_text(desc_text),
            "safety_risks": infer_safety_risks_from_text(desc_text),
        }

        desc_stats["image"] = resize_stats
        desc_stats["mode"] = "fast"
        service = await update_service_metrics(app, desc_stats)
        desc_stats["service"] = service

        risks = [SafetyRiskItem(**r) for r in payload["safety_risks"]]
        item = AnalyzeItem(
            ocr_text=payload["ocr_text"],
            image_description=payload["image_description"],
            category_titles=payload["category_titles"],
            safety_risks=risks,
            stats=desc_stats,
        )
        data = AnalyzeData(items=[item])
        return ApiResponse(code=0, message="ok", data=data)

    try:
        text, stats = await captioner.caption(
            pil_image,
            prompt=analyze_prompt,
            max_new_tokens=max_new_tokens,
            lang=lang,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            min_new_tokens=None,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"generation failed: {exc}")

    stats["image"] = resize_stats
    stats["mode"] = "auto"

    parsed = extract_first_json_object(text)
    if parsed is None:
        payload = {
            "ocr_text": "",
            "image_description": text,
            "category_titles": [],
            "safety_risks": [],
        }
        stats["parse_error"] = True
        stats["raw_text_preview"] = text[:800]
    else:
        payload = normalize_analyze_payload(parsed)

    if payload["image_description"]:
        if not payload["category_titles"]:
            payload["category_titles"] = infer_categories_from_text(payload["image_description"])
        if not payload["safety_risks"]:
            payload["safety_risks"] = infer_safety_risks_from_text(payload["image_description"])

    if not payload["ocr_text"] and not payload["image_description"] and not payload["category_titles"] and not payload["safety_risks"]:
        stats["empty_payload"] = True
        desc_text, desc_stats = await captioner.caption(
            pil_image,
            prompt=None,
            max_new_tokens=max_new_tokens,
            lang=lang,
        )
        payload["image_description"] = desc_text
        payload["category_titles"] = infer_categories_from_text(desc_text)
        payload["safety_risks"] = infer_safety_risks_from_text(desc_text)
        stats["fallback_caption"] = {
            "total_tokens": int(desc_stats.get("total_tokens", 0)),
            "timing_ms": desc_stats.get("timing_ms", {}),
        }

    service = await update_service_metrics(app, stats)
    stats["service"] = service

    risks = [SafetyRiskItem(**r) for r in payload["safety_risks"]]
    item = AnalyzeItem(
        ocr_text=payload["ocr_text"],
        image_description=payload["image_description"],
        category_titles=payload["category_titles"],
        safety_risks=risks,
        stats=stats,
    )
    data = AnalyzeData(items=[item])
    return ApiResponse(code=0, message="ok", data=data)
