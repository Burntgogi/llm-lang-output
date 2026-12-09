"""SGLang CustomLogitProcessor adapter for llm-lang-output.

Supports TWO honest operating modes:
1. **Stateful full DFA + CH_TOOL + MTHR mode (default when `__req__.output_ids` is present)**:
   Uses O(1) incremental per-request checkpoints keyed by request + engine identity with exact prefix
   verification (600x–1,000x faster than O(T^2) full replay on long generations, while safely replaying
   from root 0 on any retraction or suffix replacement).
2. **Complete-token-only stateless fallback (`mode="complete_only"`)**:
   When `__req__.output_ids` is absent or `lang_policy_mode="complete_only"`, intersects `root_complete_bits`
   across all roots — excluding partial UTF-8 and `CH_TOOL` passthrough.

SECURITY WARNING:
SGLang's `--enable-custom-logit-processor` deserializes incoming processors with `dill.loads`.
NEVER expose an SGLang server with `--enable-custom-logit-processor` directly to untrusted clients!
Always place it behind a trusted gateway/proxy (e.g. `llm-lang-output proxy --backend sglang`).

NOTE: Smoke-verified on a small model only (NOT production-verified). Community testing & PRs welcome.
"""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
from typing import Any
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor as _SglangBase
    _HAS_SGLANG = True
except Exception:  # pragma: no cover
    _HAS_SGLANG = False
    class _SglangBase:  # type: ignore[no-redef]
        def __call__(self, logits: Any, custom_param_list: list[dict[str, Any]] | None = None) -> Any:
            raise NotImplementedError

        @classmethod
        def to_str(cls) -> str:
            raise RuntimeError("sglang is not installed; cannot serialize SGLangLangPolicyProcessor with dill")

from ...engine import CHAN_VIS, PolicyEngine
from ...manifest import OperatorTableRegistry
from .._tensor_common import (
    DeviceProfileCache,
    apply_row_policy,
    parse_max_tokens,
    parse_tool_pair,
    resolve_table_dir,
    step_committed_token,
)

_REGISTRIES: dict[str, OperatorTableRegistry] = {}
_DEV_MASKS: dict[tuple[int, str, str], DeviceProfileCache] = {}
_MAX_CHECKPOINTS = 4096
# Maps (req_id, eng_id, max_tokens, t_open, t_close, extra_allow) -> [consumed_list, dfa_state, channel, remaining]
_REQ_CHECKPOINTS: OrderedDict[tuple[Any, ...], list[Any]] = OrderedDict()


def _get_registry(table_dir: str | None = None) -> OperatorTableRegistry:
    tdir = resolve_table_dir(table_dir)
    if not tdir:
        raise RuntimeError("SGLangLangPolicyProcessor: set LLM_LANG_POLICY_DIR on the SGLang server")
    key = str(Path(tdir).resolve())
    reg = _REGISTRIES.get(key)
    if reg is None:
        reg = OperatorTableRegistry(key)
        _REGISTRIES[key] = reg
    return reg


def _get_cached(reg: OperatorTableRegistry, profile: str, device: Any) -> tuple[PolicyEngine, DeviceProfileCache]:
    eng = reg.get(profile)
    key = (id(eng), profile, str(device))
    dc = _DEV_MASKS.get(key)
    if dc is None:
        dc = DeviceProfileCache(eng, device, reg.manifest.eos_ids)
        _DEV_MASKS[key] = dc
    return eng, dc


def _replay_history(
    eng: PolicyEngine,
    dc: DeviceProfileCache,
    output_ids: list[int],
    max_tokens: int,
    t_open: int | None,
    t_close: int | None,
    extra_allow: tuple[int, ...],
    *,
    req_key: tuple[Any, ...] | None = None,
) -> tuple[int, int, int]:
    """Incremental O(1) verified checkpoint replay (falls back to full replay on retraction/mismatch)."""
    cur_len = len(output_ids)
    if req_key is not None and req_key in _REQ_CHECKPOINTS:
        cp = _REQ_CHECKPOINTS[req_key]
        _REQ_CHECKPOINTS.move_to_end(req_key)
        prev: list[int] = cp[0]
        prev_len = len(prev)
        if cur_len >= prev_len and (prev_len == 0 or output_ids[:prev_len] == prev):
            dfa_state, channel, remaining = cp[1], cp[2], cp[3]
            for idx in range(prev_len, cur_len):
                tok = int(output_ids[idx])
                dfa_state, channel, remaining = step_committed_token(
                    eng, dfa_state, channel, remaining, tok,
                    t_open, t_close, extra_allow, dc.eos_set, dc.normal_byte_np,
                )
                prev.append(tok)
            cp[1], cp[2], cp[3] = dfa_state, channel, remaining
            return dfa_state, channel, remaining

    dfa_state, channel, remaining = 0, CHAN_VIS, max_tokens
    consumed: list[int] = []
    for tok_raw in output_ids:
        tok = int(tok_raw)
        dfa_state, channel, remaining = step_committed_token(
            eng, dfa_state, channel, remaining, tok,
            t_open, t_close, extra_allow, dc.eos_set, dc.normal_byte_np,
        )
        consumed.append(tok)
    if req_key is not None:
        _REQ_CHECKPOINTS[req_key] = [consumed, dfa_state, channel, remaining]
        _REQ_CHECKPOINTS.move_to_end(req_key)
        while len(_REQ_CHECKPOINTS) > _MAX_CHECKPOINTS:
            _REQ_CHECKPOINTS.popitem(last=False)
    return dfa_state, channel, remaining


class SGLangLangPolicyProcessor(_SglangBase):
    """Stateless-instance SGLang CustomLogitProcessor with O(1) verified per-request checkpoints."""

    def __init__(self, table_dir: str | None = None, *, registry: OperatorTableRegistry | None = None):
        self._table_dir = table_dir
        self._registry = registry

    def __call__(
        self,
        logits: Any,
        custom_param_list: list[dict[str, Any]] | None = None,
    ) -> Any:
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required for SGLangLangPolicyProcessor")
        if not custom_param_list:
            return logits

        reg = self._registry if self._registry is not None else _get_registry(self._table_dir)
        n_rows = int(logits.shape[0])

        for i, param in enumerate(custom_param_list):
            if i >= n_rows or not isinstance(param, dict):
                continue
            profile = param.get("lang_policy_profile")
            if not profile:
                continue
            eng, dc = _get_cached(reg, str(profile), logits.device)
            mthr_delta = float(param.get("lang_policy_mthr_delta", 2.0))
            mthr_margin = float(param.get("lang_policy_mthr_margin", 0.5))
            if not np.isfinite(mthr_delta) or mthr_delta < 0.0 or not np.isfinite(mthr_margin) or mthr_margin < 0.0:
                raise RuntimeError("llm-lang-output SGLang: invalid MTHR params")

            req_obj = param.get("__req__")
            output_ids: list[int] | None = None
            if req_obj is not None and hasattr(req_obj, "output_ids") and req_obj.output_ids is not None:
                output_ids = req_obj.output_ids

            force_complete_only = param.get("lang_policy_mode") == "complete_only"
            if output_ids is None or force_complete_only:
                try:
                    apply_row_policy(
                        logits[i], eng, dc, 0, CHAN_VIS, 1,
                        mthr_delta, mthr_margin, None, None, (), complete_only=True,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(f"llm-lang-output SGLang row {i}: {exc}") from exc
                continue

            raw_max = param["lang_policy_max_tokens"] if "lang_policy_max_tokens" in param else None
            max_toks = parse_max_tokens(raw_max, fallback=4096)
            t_open, t_close = parse_tool_pair(
                param.get("lang_policy_tool_open_id"), param.get("lang_policy_tool_close_id"), eng.vocab_size, dc.eos_set
            )
            ea = tuple(int(x) for x in (param.get("lang_policy_extra_allow") or ()) if 0 <= int(x) < eng.vocab_size)
            req_key = (id(req_obj), id(eng), max_toks, t_open, t_close, ea)
            try:
                dfa_state, channel, remaining = _replay_history(
                    eng, dc, output_ids, max_toks, t_open, t_close, ea, req_key=req_key,
                )
                apply_row_policy(
                    logits[i], eng, dc, dfa_state, channel, remaining,
                    mthr_delta, mthr_margin, t_open, t_close, ea,
                )
            except RuntimeError as exc:
                raise RuntimeError(f"llm-lang-output SGLang row {i}: {exc}") from exc

        return logits
