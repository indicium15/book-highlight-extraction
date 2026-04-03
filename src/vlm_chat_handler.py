"""
Chat handlers that honour MTMD `use_gpu` (vision encoder).

Upstream llama-cpp-python hardcodes `ctx_params.use_gpu = True` in
Llava15ChatHandler._init_mtmd_context, so CLIP always uses Metal on macOS even
when `n_gpu_layers=0`. That path can segfault (ggml_metal_buffer_is_shared in
clip_image_batch_encode). These subclasses set `use_gpu` from config.
"""

from __future__ import annotations

import llama_cpp.llama as llama
import llama_cpp.llama_cpp as llama_cpp
from llama_cpp._utils import suppress_stdout_stderr
from llama_cpp.llama_chat_format import Llava15ChatHandler, Qwen25VLChatHandler


def _init_mtmd_context_configurable(
    self: Llava15ChatHandler,
    llama_model: llama.Llama,
    *,
    use_gpu_vision: bool,
) -> None:
    if self.mtmd_ctx is not None:
        return

    with suppress_stdout_stderr(disable=self.verbose):
        ctx_params = self._mtmd_cpp.mtmd_context_params_default()
        ctx_params.use_gpu = use_gpu_vision
        ctx_params.print_timings = self.verbose
        ctx_params.n_threads = llama_model.n_threads
        ctx_params.flash_attn_type = (
            llama_cpp.LLAMA_FLASH_ATTN_TYPE_ENABLED
            if (
                llama_model.context_params.flash_attn_type
                == llama_cpp.LLAMA_FLASH_ATTN_TYPE_ENABLED
            )
            else llama_cpp.LLAMA_FLASH_ATTN_TYPE_DISABLED
        )

        self.mtmd_ctx = self._mtmd_cpp.mtmd_init_from_file(
            self.clip_model_path.encode(), llama_model.model, ctx_params
        )

        if self.mtmd_ctx is None:
            raise ValueError(
                f"Failed to load mtmd context from: {self.clip_model_path}"
            )

        if not self._mtmd_cpp.mtmd_support_vision(self.mtmd_ctx):
            raise ValueError("Vision is not supported by this model")

        def mtmd_free() -> None:
            with suppress_stdout_stderr(disable=self.verbose):
                if self.mtmd_ctx is not None:
                    self._mtmd_cpp.mtmd_free(self.mtmd_ctx)
                    self.mtmd_ctx = None

        self._exit_stack.callback(mtmd_free)


class Llava15ChatHandlerConfigurable(Llava15ChatHandler):
    def __init__(
        self,
        clip_model_path: str,
        *,
        use_gpu_vision: bool = False,
        verbose: bool = False,
    ) -> None:
        self._use_gpu_vision = use_gpu_vision
        super().__init__(clip_model_path, verbose=verbose)

    def _init_mtmd_context(self, llama_model: llama.Llama) -> None:
        _init_mtmd_context_configurable(
            self,
            llama_model,
            use_gpu_vision=self._use_gpu_vision,
        )


class Qwen25VLChatHandlerConfigurable(Qwen25VLChatHandler):
    def __init__(
        self,
        clip_model_path: str,
        *,
        use_gpu_vision: bool = False,
        verbose: bool = False,
    ) -> None:
        self._use_gpu_vision = use_gpu_vision
        super().__init__(clip_model_path, verbose=verbose)

    def _init_mtmd_context(self, llama_model: llama.Llama) -> None:
        _init_mtmd_context_configurable(
            self,
            llama_model,
            use_gpu_vision=self._use_gpu_vision,
        )
