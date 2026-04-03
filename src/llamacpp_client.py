"""
In-process llama.cpp inference via llama-cpp-python (Metal on Apple Silicon).

Loads a vision-language GGUF + mmproj once per unique config key and reuses
the handle for batch extraction.

Inference runs on the **calling thread**. Do not run `create_chat_completion` from
a pool thread: Metal/GGML can segfault when the Llama handle is used from a
different thread than model setup.
"""

from __future__ import annotations

import signal
import sys
import threading
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_llama_lock = threading.Lock()
_llama_cache: dict[tuple[Any, ...], Any] = {}


def _handler_class(name: str):
    from src.vlm_chat_handler import Llava15ChatHandlerConfigurable, Qwen25VLChatHandlerConfigurable

    key = name.lower().strip().replace("_", "-")
    if key in ("qwen25vl", "qwen2.5-vl", "qwen2-vl"):
        return Qwen25VLChatHandlerConfigurable
    if key in ("llava-1-5", "llava15", "llava"):
        return Llava15ChatHandlerConfigurable
    raise ValueError(
        f"Unknown model.chat_handler {name!r}. "
        "Try 'qwen25vl' (Qwen2.5/3-VL GGUF) or 'llava-1-5'."
    )


def _cache_key(cfg: dict[str, Any]) -> tuple[Any, ...]:
    m = cfg["model"]
    n_batch = int(m.get("n_batch", 512))
    n_ubatch = m.get("n_ubatch")
    if n_ubatch is None:
        n_ubatch = min(n_batch, 256)
    else:
        n_ubatch = int(n_ubatch)
    ngl = int(m.get("n_gpu_layers", -1))
    offload = m.get("offload_kqv")
    if offload is None:
        offload = ngl != 0
    use_gpu_vision = bool(m.get("use_gpu_vision", False))
    return (
        Path(m["gguf_path"]).expanduser().resolve(),
        Path(m["mmproj_path"]).expanduser().resolve(),
        m.get("chat_handler", "qwen25vl"),
        m.get("n_ctx", 8192),
        ngl,
        n_batch,
        n_ubatch,
        bool(offload),
        use_gpu_vision,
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

        n_batch = int(m.get("n_batch", 512))
        n_ubatch = m.get("n_ubatch")
        if n_ubatch is None:
            n_ubatch = min(n_batch, 256)
        else:
            n_ubatch = int(n_ubatch)

        ngl = int(m.get("n_gpu_layers", -1))
        offload_kqv = m.get("offload_kqv")
        if offload_kqv is None:
            offload_kqv = ngl != 0

        Handler = _handler_class(str(m.get("chat_handler", "qwen25vl")))
        use_gpu_vision = bool(m.get("use_gpu_vision", False))
        chat_handler = Handler(
            clip_model_path=str(mmproj),
            use_gpu_vision=use_gpu_vision,
            verbose=False,
        )

        llm = Llama(
            model_path=str(gguf),
            chat_handler=chat_handler,
            n_gpu_layers=ngl,
            n_ctx=int(m.get("n_ctx", 8192)),
            n_batch=n_batch,
            n_ubatch=n_ubatch,
            n_threads=m.get("n_threads"),
            verbose=False,
            no_perf=True,
            offload_kqv=bool(offload_kqv),
        )
        _llama_cache[key] = llm
        return llm


def _run_on_caller_thread_with_timeout(fn: Callable[[], T], seconds: float) -> T:
    """
    Run *fn* on the **current** thread.

    Timeouts use SIGALRM / ITIMER_REAL on Unix when running on the main thread.
    Timeouts are best-effort: native code may not interrupt promptly.
    """
    if seconds <= 0:
        return fn()

    if sys.platform == "win32":
        return fn()

    if threading.current_thread() is not threading.main_thread():
        # Signal-based timeouts are undefined off the main thread; run without.
        return fn()

    def _on_alarm(signum: int, frame: Any) -> None:
        raise TimeoutError(
            f"llama.cpp chat completion exceeded {seconds}s timeout"
        )

    old_handler = signal.signal(signal.SIGALRM, _on_alarm)
    old_itimer = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.setitimer(signal.ITIMER_REAL, float(seconds))
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, *old_itimer)
        signal.signal(signal.SIGALRM, old_handler)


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

    out = _run_on_caller_thread_with_timeout(_call, timeout)

    choice = out["choices"][0]
    content = choice["message"].get("content")
    if content is None:
        return ""
    return str(content).strip()
