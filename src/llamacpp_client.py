"""
In-process llama.cpp inference via llama-cpp-python (Metal on Apple Silicon).

Loads a vision-language GGUF + mmproj once per unique config key and reuses
the handle for batch extraction.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_llama_lock = threading.Lock()
_llama_cache: dict[tuple[Any, ...], Any] = {}


def _handler_class(name: str):
    from llama_cpp.llama_chat_format import Llava15ChatHandler, Qwen25VLChatHandler

    key = name.lower().strip().replace("_", "-")
    if key in ("qwen25vl", "qwen2.5-vl", "qwen2-vl"):
        return Qwen25VLChatHandler
    if key in ("llava-1-5", "llava15", "llava"):
        return Llava15ChatHandler
    raise ValueError(
        f"Unknown model.chat_handler {name!r}. "
        "Try 'qwen25vl' (Qwen2.5/3-VL GGUF) or 'llava-1-5'."
    )


def _cache_key(cfg: dict[str, Any]) -> tuple[Any, ...]:
    m = cfg["model"]
    return (
        Path(m["gguf_path"]).expanduser().resolve(),
        Path(m["mmproj_path"]).expanduser().resolve(),
        m.get("chat_handler", "qwen25vl"),
        m.get("n_ctx", 8192),
        m.get("n_gpu_layers", -1),
        m.get("n_batch", 512),
        m.get("n_threads"),
    )


def get_llama(cfg: dict[str, Any]) -> Any:
    """Return a cached Llama instance for the given config."""
    from llama_cpp import Llama

    key = _cache_key(cfg)
    with _llama_lock:
        if key in _llama_cache:
            return _llama_cache[key]

        m = cfg["model"]
        gguf = key[0]
        mmproj = key[1]
        if not gguf.is_file():
            raise FileNotFoundError(f"GGUF model not found: {gguf}")
        if not mmproj.is_file():
            raise FileNotFoundError(f"Vision projector (mmproj) not found: {mmproj}")

        Handler = _handler_class(str(m.get("chat_handler", "qwen25vl")))
        chat_handler = Handler(clip_model_path=str(mmproj), verbose=False)

        llm = Llama(
            model_path=str(gguf),
            chat_handler=chat_handler,
            n_gpu_layers=int(m.get("n_gpu_layers", -1)),
            n_ctx=int(m.get("n_ctx", 8192)),
            n_batch=int(m.get("n_batch", 512)),
            n_threads=m.get("n_threads"),
            verbose=False,
        )
        _llama_cache[key] = llm
        return llm


def run_with_timeout(fn: Callable[[], T], seconds: float) -> T:
    """Run *fn* in a worker thread and enforce a wall-clock timeout."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(fn)
        return fut.result(timeout=seconds)


def chat_completion(cfg: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    """
    Run a single multimodal chat completion and return assistant text.

    Honors model.timeout (seconds) and model.max_tokens.
    """
    llm = get_llama(cfg)
    m = cfg["model"]
    max_tokens = int(m.get("max_tokens", 8192))
    timeout = float(m.get("timeout", 120))

    def _call() -> Any:
        return llm.create_chat_completion(
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
        )

    try:
        out = run_with_timeout(_call, timeout)
    except FuturesTimeout as exc:
        raise TimeoutError(
            f"llama.cpp chat completion exceeded {timeout}s timeout"
        ) from exc

    choice = out["choices"][0]
    content = choice["message"].get("content")
    if content is None:
        return ""
    return str(content).strip()
