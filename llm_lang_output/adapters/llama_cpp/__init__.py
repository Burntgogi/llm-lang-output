"""llama.cpp `llama_sampler_i` adapter and fail-closed `llama-server` patcher."""
from .patch_llama_cpp import patch_llama_cpp_checkout

__all__ = ["patch_llama_cpp_checkout"]
