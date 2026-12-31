"""Calls to the NVIDIA API catalog (build.nvidia.com).

One place for every model call in the lab:
    chat(...)            tool-calling LLM            (activity 3)
    vlm(image, prompt)   Cosmos Reason 2, image in   (activities 4, 5)
    predict_video(...)   Cosmos Predict, video out   (activity 5)

Features:
  * The key is read from .env (NVIDIA_API_KEY). It is never printed.
  * Retries with backoff on rate limits and server errors.
  * A disk cache keyed by the request: re-running a cell costs nothing.
    Pass cache=False when you WANT a fresh answer (e.g. comparing runs).
  * Fallbacks: calls with a `tag` can replay a saved output from fallbacks/
    when USE_FALLBACK is on, or automatically when the API fails.
    The instructor records them by setting RECORD_FALLBACKS = True.
  * CALL_LOG: model, seconds and source of every call (for the debrief table).

Model names and endpoints can be overridden in .env (LLM_MODEL, VLM_MODEL,
PREDICT_URL). Check each on build.nvidia.com before the session.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
# Nemotron 3.5 "thinks" before answering by default; off is faster and cheaper for tool calling.
LLM_THINKING = os.getenv("LLM_THINKING", "0") == "1"
VLM_MODEL = os.getenv("VLM_MODEL", "nvidia/cosmos-reason2-8b")
PREDICT_URL = os.getenv("PREDICT_URL", "https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos-predict1-5b")
NVCF_STATUS_URL = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status/{}"

USE_FALLBACK = os.getenv("USE_FALLBACK", "0") == "1"
RECORD_FALLBACKS = os.getenv("RECORD_FALLBACKS", "0") == "1"

CACHE_DIR = ROOT / ".cache" / "nvidia"
FALLBACK_DIR = ROOT / "fallbacks"
RUNS_DIR = ROOT / "runs"

CALL_LOG: list[dict[str, Any]] = []

_client = None


class MissingKeyError(RuntimeError):
    pass


def _key() -> str:
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not key or key.startswith("nvapi-xxxx"):
        raise MissingKeyError(
            "NVIDIA_API_KEY is not set. Copy .env.example to .env and paste your team key, "
            "then restart the kernel. (Or set lab.nvidia.USE_FALLBACK = True to use saved outputs.)")
    return key


def key_status() -> str:
    """Say whether a key is configured, without revealing it."""
    try:
        k = _key()
    except MissingKeyError:
        return "no key"
    return f"key set ({k[:6]}..., {len(k)} chars)"


def client():
    """The shared OpenAI-compatible client for build.nvidia.com."""
    global _client
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(base_url=BASE_URL, api_key=_key(), max_retries=4, timeout=120)
    return _client


# --------------------------------------------------------------------------- cache

def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _read_json(path: Path) -> Any | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _log(kind: str, model: str, seconds: float, source: str, tag: str | None) -> None:
    CALL_LOG.append({"kind": kind, "model": model, "seconds": round(seconds, 2), "source": source, "tag": tag})


def _cached_call(kind: str, model: str, request: dict, do_call, tag: str | None, cache: bool) -> Any:
    """Shared cache / fallback / record logic for JSON-able results."""
    key = _hash({"kind": kind, "model": model, **request})
    cache_path = CACHE_DIR / f"{key}.json"
    fb_path = FALLBACK_DIR / f"{tag}.json" if tag else None

    if USE_FALLBACK:
        if fb_path and fb_path.exists():
            _log(kind, model, 0.0, "fallback", tag)
            return _read_json(fb_path)
        raise RuntimeError(f"USE_FALLBACK is on but there is no saved output for tag {tag!r}.")

    if cache and cache_path.exists():
        _log(kind, model, 0.0, "cache", tag)
        return _read_json(cache_path)

    t0 = time.perf_counter()
    try:
        result = do_call()
    except MissingKeyError:
        raise
    except Exception as e:
        if fb_path and fb_path.exists():
            print(f"[nvidia] {kind} call failed ({type(e).__name__}); using saved output '{tag}'.")
            _log(kind, model, time.perf_counter() - t0, "fallback-after-error", tag)
            return _read_json(fb_path)
        raise
    _log(kind, model, time.perf_counter() - t0, "api", tag)

    _write_json(cache_path, result)
    if RECORD_FALLBACKS and fb_path:
        _write_json(fb_path, result)
    return result


# --------------------------------------------------------------------------- LLM

def chat(messages: list[dict], tools: list[dict] | None = None, model: str | None = None,
         temperature: float = 0.2, max_tokens: int = 1024, tag: str | None = None,
         cache: bool = True, kind: str = "llm", thinking: bool | None = None, **extra) -> dict:
    """One chat-completion call. Returns the assistant message as a plain dict:
    {"role": "assistant", "content": str | None, "tool_calls": [...] | None}.

    thinking: let a reasoning model think before answering (default: LLM_THINKING for the LLM;
    left to the model's own default for other models, e.g. the VLM).
    """
    model = model or LLM_MODEL
    if thinking is None and model == LLM_MODEL:
        thinking = LLM_THINKING
    if thinking is not None:
        extra.setdefault("extra_body", {"chat_template_kwargs": {"enable_thinking": thinking}})
    request = {"messages": messages, "tools": tools, "temperature": temperature,
               "max_tokens": max_tokens, **extra}

    def do_call():
        kwargs = {k: v for k, v in request.items() if v is not None}
        resp = client().chat.completions.create(model=model, **kwargs)
        msg = resp.choices[0].message
        out = {"role": "assistant", "content": msg.content, "tool_calls": None}
        if msg.tool_calls:
            out["tool_calls"] = [{"id": tc.id, "type": "function",
                                  "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                 for tc in msg.tool_calls]
        return out

    return _cached_call(kind, model, request, do_call, tag, cache)


# --------------------------------------------------------------------------- VLM

def image_to_data_url(image: np.ndarray | bytes | str | Path, fmt: str = "PNG") -> str:
    """Encode an RGB array, PNG bytes or an image file as a base64 data URL."""
    if isinstance(image, (str, Path)):
        image = Path(image).read_bytes()
    if isinstance(image, np.ndarray):
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format=fmt)
        image = buf.getvalue()
        mime = f"image/{fmt.lower()}"
    else:
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(image).decode()}"


def vlm(image, prompt: str, model: str | None = None, temperature: float = 0.2,
        max_tokens: int = 2048, tag: str | None = None, cache: bool = True) -> str:
    """Ask a vision-language model about one image. Returns the text answer."""
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
        {"type": "text", "text": prompt},
    ]}]
    msg = chat(messages, model=model or VLM_MODEL, temperature=temperature,
               max_tokens=max_tokens, tag=tag, cache=cache, kind="vlm")
    return msg["content"] or ""


def extract_json(text: str) -> Any:
    """Pull the first JSON object or array out of a model's answer.

    Handles ```json fences and reasoning text such as <think>...</think> before the answer.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fence:
        text = fence.group(1)
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No JSON found in model output: {text[:200]!r}")


# --------------------------------------------------------------------------- world model

def predict_video(image, prompt: str, tag: str | None = None, cache: bool = True,
                  url: str | None = None, extra: dict | None = None, timeout_s: int = 240) -> Path:
    """Send an image + text prompt to Cosmos Predict; save and return the predicted video (MP4).

    The request format follows the build.nvidia.com Cosmos API (JSON with "prompt" and an
    "image" data URL; long jobs answer 202 and are polled). CHECK THE MODEL PAGE: field names
    and the URL change between Cosmos versions. Override with `url` and `extra`.
    """
    import requests

    url = url or PREDICT_URL
    body = {"prompt": prompt, "image": image_to_data_url(image, fmt="JPEG"), **(extra or {})}
    key = _hash({"kind": "predict", "url": url, **body})
    cache_path = CACHE_DIR / f"{key}.mp4"
    fb_path = FALLBACK_DIR / f"{tag}.mp4" if tag else None
    RUNS_DIR.mkdir(exist_ok=True)
    out_path = RUNS_DIR / f"{tag or key}.mp4"

    def finish(src: Path, source: str, seconds: float) -> Path:
        _log("world-model", url.rsplit("/", 1)[-1], seconds, source, tag)
        out_path.write_bytes(src.read_bytes())
        return out_path

    if USE_FALLBACK:
        if fb_path and fb_path.exists():
            return finish(fb_path, "fallback", 0.0)
        raise RuntimeError(f"USE_FALLBACK is on but there is no saved video for tag {tag!r}.")
    if cache and cache_path.exists():
        return finish(cache_path, "cache", 0.0)

    headers = {"Authorization": f"Bearer {_key()}", "Accept": "application/json"}
    t0 = time.perf_counter()
    try:
        resp = None
        for attempt in range(3):                     # whole call is capped at timeout_s
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("Cosmos Predict did not answer in time")
            resp = requests.post(url, headers=headers, json=body, timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * 3)
                continue
            break
        while resp.status_code == 202:  # still running: poll
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError("Cosmos Predict did not finish in time")
            req_id = resp.headers.get("NVCF-REQID")
            time.sleep(5)
            resp = requests.get(NVCF_STATUS_URL.format(req_id), headers=headers, timeout=120)
        resp.raise_for_status()
        video = _video_bytes_from_response(resp)
    except MissingKeyError:
        raise
    except Exception as e:
        if fb_path and fb_path.exists():
            print(f"[nvidia] world-model call failed ({type(e).__name__}: {e}); using saved video '{tag}'.")
            return finish(fb_path, "fallback-after-error", time.perf_counter() - t0)
        raise

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(video)
    if RECORD_FALLBACKS and fb_path:
        FALLBACK_DIR.mkdir(exist_ok=True)
        fb_path.write_bytes(video)
    return finish(cache_path, "api", time.perf_counter() - t0)


def _video_bytes_from_response(resp) -> bytes:
    """Accept a raw MP4, or JSON carrying base64 video under a common key."""
    ctype = resp.headers.get("Content-Type", "")
    if "json" not in ctype:
        return resp.content
    data = resp.json()
    for k in ("video", "b64_video", "output", "data"):
        v = data.get(k) if isinstance(data, dict) else None
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, dict):
            v = v.get("b64_json") or v.get("video") or v.get("data")
        if isinstance(v, str):
            return base64.b64decode(v.split(",", 1)[-1])
    raise ValueError(f"Unrecognised Cosmos response keys: {list(data)[:10]}")


def call_log_table() -> str:
    """CALL_LOG as a small text table (for the debrief)."""
    rows = [f"{'kind':<12} {'model':<34} {'seconds':>7}  source"]
    for r in CALL_LOG:
        rows.append(f"{r['kind']:<12} {r['model']:<34} {r['seconds']:>7}  {r['source']}")
    return "\n".join(rows)
