"""vLLM V1 LogitsProcessor plugin (`vllm.logits_processors` entrypoint).

Status: Smoke-verified on a small model only; NOT production-verified at scale.
Community testing and contributions welcome!
"""
from .processor import LangPolicyLogitsProcessor

__all__ = ["LangPolicyLogitsProcessor"]
