"""SGLang CustomLogitProcessor adapter.

Status: Smoke-verified on a small model only; NOT production-verified at scale.
Community testing and contributions welcome!
"""
from .processor import SGLangLangPolicyProcessor

__all__ = ["SGLangLangPolicyProcessor"]
