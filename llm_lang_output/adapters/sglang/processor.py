"""SGLang CustomLogitProcessor adapter for llm-lang-output.

Supports TWO honest operating modes:
1. **Stateful full DFA + CH_TOOL + MTHR mode (default when `__req__.output_ids` is present)**:
   Reads `custom_param_list[i]["__req__"].output_ids` (confirmed in upstream SGLang SRT) to replay/advance
   per-request DFA + `CH_TOOL` + remaining budget safely across interleaved batches and retractions without
   mutating shared processor state across requests.
2. **Complete-token-only stateless fallback (`mode="complete_only"`)**:
   If an older/custom SGLang build omits `__req__.output_ids`, uses the intersection of `root_complete_bits`
   across all complete roots (plus confirmed EOG) — excluding partial UTF-8 tokens and `CH_TOOL` passthrough —
   and explicitly reports fallback mode rather than faking multi-byte state.

SECURITY WARNING:
SGLang's `--enable-custom-logit-processor` deserializes incoming processors with `dill.loads`.
NEVER expose an SGLang server with `--enable-custom-logit-processor` directly to untrusted clients!
Always place it behind a trusted gateway/proxy (e.g. `llm-lang-output proxy --backend sglang`) that strips
client-supplied `custom_logit_processor` and `custom_params`.

NOTE: Smoke-verified on a small model only (NOT production-verified). Community testing & PRs welcome.
"""
from __future__ import annotations
import os
from typing import Any
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor as _SglangBase
except Exception:  # pragma: no cover — offline unit testing without SGLang installed
    class _SglangBase:  # type: ignore[no-redef]
        def __call__(self, logits: Any, custom_param_list: list[dict[str, Any]] | None = None) -> Any:
            raise NotImplementedError

        @classmethod
        def to_str(cls) -> str:
            return f"{cls.__module__}.{cls.__qualname__}"

from ...engine import CHAN_TOOL, CHAN_VIS, INVALID_STATE, PolicyEngine
from ...manifest import OperatorTableRegistry


_PROCESS_REGISTRY: OperatorTableRegistry | None = None
_DEV_MASKS: dict[tuple[str, str], dict[str, Any]] = {}


def _get_registry(table_dir: str | None = None) -> OperatorTableRegistry:
    global _PROCESS_REGISTRY
    if table_dir:
        return OperatorTableRegistry(table_dir)
    if _PROCESS_REGISTRY is None:
        tdir = os.environ.get("LLM_LANG_POLICY_DIR") or os.environ.get("LLAMA_LANG_POLICY_DIR") or os.environ.get("STRATA_Q4LP_DIR")
        if not tdir:
            raise RuntimeError("SGLangLangPolicyProcessor: set LLM_LANG_POLICY_DIR on the SGLang server")
        _PROCESS_REGISTRY = OperatorTableRegistry(tdir)
    return _PROCESS_REGISTRY


def _get_cached_tensors(reg: OperatorTableRegistry, profile: str, device: Any) -> tuple[PolicyEngine, dict[str, Any]]:
    assert torch is not None
    eng = reg.get(profile)
    key = (profile, str(device))
    entry = _DEV_MASKS.get(key)
    if entry is None:
        roots = np.zeros((eng.num_roots, eng.vocab_size), dtype=bool)
        for r in range(eng.num_roots):
            roots[r] = eng.valid_bool_mask(r, 0)
        entry = {
            "roots": torch.from_numpy(roots).to(device=device, dtype=torch.bool),
            "complete_only": torch.from_numpy(eng.complete_only_bool_mask()).to(device=device, dtype=torch.bool),
            "target_script": torch.from_numpy(eng.target_script_bool_mask()).to(device=device, dtype=torch.bool),
            "partial": {},
        }
        _DEV_MASKS[key] = entry
    return eng, entry


def _replay_history(
    eng: PolicyEngine,
    output_ids: list[int],
    max_tokens: int,
    tool_open_id: int | None,
    tool_close_id: int | None,
    extra_allow: tuple[int, ...],
) -> tuple[int, int, int]:
    """Pure-function replay of committed output_ids -> (dfa_state, channel, remaining)."""
    dfa_state = 0
    channel = CHAN_VIS
    remaining = max(0, int(max_tokens))
    for tok in output_ids:
        if remaining <= 0:
            raise RuntimeError("llm-lang-output SGLang: budget_exceeded")
        rem_after = remaining - 1
        remaining = rem_after
        if channel == CHAN_TOOL:
            if tool_close_id is not None and tok == tool_close_id:
                channel = CHAN_VIS
                dfa_state = 0
            continue
        if tool_open_id is not None and tok == tool_open_id:
            channel = CHAN_TOOL
            dfa_state = 0
            continue
        if tok in extra_allow and dfa_state < eng.num_roots and not eng.is_allowed(dfa_state, tok, rem_after):
            dfa_state = 0
            continue
        nxt = eng.advance_token(dfa_state, int(tok))
        if nxt == INVALID_STATE:
            raise RuntimeError(f"llm-lang-output SGLang: rejected_commit_token_{tok}")
        dfa_state = nxt
    return dfa_state, channel, remaining


class SGLangLangPolicyProcessor(_SglangBase):
    """Stateless-instance, per-row pure-replay SGLang CustomLogitProcessor."""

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
        n_rows, v_dim = logits.shape
        ninf = float("-inf")

        for i, param in enumerate(custom_param_list):
            if i >= n_rows or not isinstance(param, dict):
                continue
            profile = param.get("lang_policy_profile")
            if not profile:
                continue
            eng, cache = _get_cached_tensors(reg, str(profile), logits.device)
            row = logits[i]
            V = min(v_dim, eng.vocab_size)
            row_v = row[:V]

            mthr_delta = float(param.get("lang_policy_mthr_delta", 2.0))
            mthr_margin = float(param.get("lang_policy_mthr_margin", 0.5))
            if not np.isfinite(mthr_delta) or mthr_delta < 0.0 or not np.isfinite(mthr_margin) or mthr_margin < 0.0:
                raise RuntimeError("llm-lang-output SGLang: invalid MTHR params")

            req_obj = param.get("__req__")
            output_ids = None
            if req_obj is not None:
                if hasattr(req_obj, "output_ids_with_uncommitted") and req_obj.output_ids_with_uncommitted is not None:
                    output_ids = list(req_obj.output_ids_with_uncommitted)
                elif hasattr(req_obj, "output_ids") and req_obj.output_ids is not None:
                    output_ids = list(req_obj.output_ids)

            force_complete_only = param.get("lang_policy_mode") == "complete_only"

            if output_ids is None or force_complete_only:
                # Honest complete-token-only stateless fallback (no partial UTF-8, no CH_TOOL)
                allowed = cache["complete_only"][:V]
                dfa_state = 0
            else:
                max_toks = int(param.get("lang_policy_max_tokens") or 4096)
                t_open = param.get("lang_policy_tool_open_id")
                t_close = param.get("lang_policy_tool_close_id")
                if t_open is not None and t_close is not None:
                    t_open, t_close = int(t_open), int(t_close)
                    if not (0 <= t_open < eng.vocab_size and 0 <= t_close < eng.vocab_size and t_open != t_close):
                        t_open = t_close = None
                else:
                    t_open = t_close = None
                ea = tuple(int(x) for x in (param.get("lang_policy_extra_allow") or ()) if 0 <= int(x) < eng.vocab_size)
                dfa_state, channel, remaining = _replay_history(eng, output_ids, max_toks, t_open, t_close, ea)
                if remaining <= 0:
                    raise RuntimeError(f"llm-lang-output SGLang row {i}: budget_exceeded")
                rem_after = remaining - 1

                if channel == CHAN_TOOL:
                    assert t_open is not None and t_close is not None
                    if rem_after == 0:
                        allowed = torch.zeros(V, dtype=torch.bool, device=row.device)
                        allowed[t_close] = True
                    else:
                        allowed = torch.ones(V, dtype=torch.bool, device=row.device)
                        allowed[t_open] = False
                        for eid in reg.manifest.eos_ids:
                            if 0 <= eid < V:
                                allowed[eid] = False
                    row_v.masked_fill_(~allowed, ninf)
                    if V < v_dim:
                        row[V:].fill_(ninf)
                    continue

                capped = min(rem_after, eng.max_closing_dist)
                if dfa_state < eng.num_roots and (capped == 0 or eng.root_partial_edge_count == 0):
                    allowed = cache["roots"][dfa_state][:V]
                else:
                    pk = (dfa_state, capped)
                    allowed = cache["partial"].get(pk)
                    if allowed is None:
                        allowed = torch.from_numpy(eng.valid_bool_mask(dfa_state, capped)).to(device=row.device, dtype=torch.bool)
                        cache["partial"][pk] = allowed
                    allowed = allowed[:V]

                if (t_open is not None and dfa_state < eng.num_roots and rem_after >= 1) or (ea and dfa_state < eng.num_roots):
                    allowed = allowed.clone()
                    if t_open is not None and dfa_state < eng.num_roots and rem_after >= 1 and t_open < V:
                        allowed[t_open] = True
                    for tid in ea:
                        if 0 <= tid < V:
                            allowed[tid] = True

            allowed_vals = row_v[allowed]
            if torch.isnan(allowed_vals).any() or torch.isposinf(allowed_vals).any():
                raise RuntimeError(f"llm-lang-output SGLang row {i}: non_finite_logit")
            finite_allowed = allowed_vals[torch.isfinite(allowed_vals)]
            if finite_allowed.numel() == 0:
                raise RuntimeError(f"llm-lang-output SGLang row {i}: empty_support")

            do_mthr = False
            if mthr_delta > 0.0 and dfa_state < eng.num_roots:
                max_valid = finite_allowed.max()
                forbid_vals = row_v[~allowed]
                forbid_finite = forbid_vals[torch.isfinite(forbid_vals)]
                if forbid_finite.numel() > 0:
                    max_forbid = forbid_finite.max()
                    if bool((max_forbid > max_valid + mthr_margin).item()):
                        do_mthr = True

            row_v.masked_fill_(~allowed, ninf)
            if V < v_dim:
                row[V:].fill_(ninf)
            if do_mthr:
                boost_mask = allowed & cache["target_script"][:V] & torch.isfinite(row_v)
                row_v[boost_mask] += mthr_delta

        return logits
