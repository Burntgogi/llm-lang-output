"""vLLM V1 batch-level LogitsProcessor plugin for llm-lang-output.

- Loaded via `pyproject.toml` `[project.entry-points."vllm.logits_processors"]` or CLI `--logits-processors`.
- `is_argmax_invariant() -> False` so greedy requests also invoke policy masking & MTHR.
- Applies `BatchUpdate` in upstream vLLM V1 order: `removed` -> `added` -> sequential immediate `moved`
  (preserving exact row identity across unprotected swaps and overlapping moves).
- Reconciles `output_token_ids` on every `apply()` with prefix-snapshot verification (detects both
  shortened retractions and equal-length suffix replacements) using native-exact transition rules.

NOTE: Smoke-verified on a small model only (NOT production-verified). Community testing & PRs welcome.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor as _VllmBase
except Exception:  # pragma: no cover
    try:
        from vllm.sample.logits_processor import BatchUpdate, LogitsProcessor as _VllmBase  # type: ignore[import-not-found,no-redef]
    except Exception:
        BatchUpdate = Any  # type: ignore[assignment,misc]
        class _VllmBase:  # type: ignore[no-redef]
            pass

from ...engine import CHAN_TOOL, CHAN_VIS, PolicyEngine
from ...manifest import OperatorTableRegistry
from .._tensor_common import (
    DeviceProfileCache,
    apply_row_policy,
    parse_max_tokens,
    parse_tool_pair,
    resolve_table_dir,
    step_committed_token,
)


@dataclass
class _ReqPolicyState:
    profile: str
    engine: PolicyEngine
    cache: DeviceProfileCache
    output_token_ids: list[int]
    initial_max_tokens: int
    consumed: list[int] = field(default_factory=list)
    dfa_state: int = 0
    channel: int = CHAN_VIS
    remaining: int = 4096
    mthr_delta: float = 2.0
    mthr_margin: float = 0.5
    tool_open_id: int | None = None
    tool_close_id: int | None = None
    extra_allow: tuple[int, ...] = ()
    error: str | None = None


class LangPolicyLogitsProcessor(_VllmBase):
    """vLLM V1 stateful batch LogitsProcessor enforcing Q4LP v4 byte DFA + MTHR + CH_TOOL."""

    def __init__(
        self,
        vllm_config: Any = None,
        device: Any = None,
        is_pin_memory: bool = False,
        *,
        table_dir: str | None = None,
        registry: OperatorTableRegistry | None = None,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required for LangPolicyLogitsProcessor")
        # Do NOT call super().__init__: vLLM V1's abstract LogitsProcessor.__init__ raises NotImplementedError!
        self.vllm_config = vllm_config
        self.is_pin_memory = is_pin_memory
        self.device = device if device is not None else torch.device("cpu")
        tdir = resolve_table_dir(table_dir)
        self.registry: OperatorTableRegistry | None = registry
        if self.registry is None and tdir:
            self.registry = OperatorTableRegistry(tdir)
        self._dev_cache: dict[tuple[int, str], DeviceProfileCache] = {}
        self._req_states: dict[int, _ReqPolicyState] = {}
        self.stats = {"apply_rows": 0, "forbid_top1_blocked": 0, "mthr_triggered": 0, "tool_rows": 0}

    @classmethod
    def validate_params(cls, params: Any) -> None:
        extra = getattr(params, "extra_args", None) or {}
        if not isinstance(extra, dict):
            return
        prof = extra.get("lang_policy_profile")
        if prof is not None and not isinstance(prof, str):
            raise ValueError("lang_policy_profile must be a string")
        for k in ("lang_policy_mthr_delta", "lang_policy_mthr_margin"):
            if k in extra:
                v = float(extra[k])
                if not np.isfinite(v) or v < 0.0:
                    raise ValueError(f"{k} must be finite >= 0")
        if "lang_policy_max_tokens" in extra and extra["lang_policy_max_tokens"] is not None:
            parse_max_tokens(extra["lang_policy_max_tokens"])

    def is_argmax_invariant(self) -> bool:
        return False

    def _get_device_cache(self, profile: str) -> tuple[PolicyEngine, DeviceProfileCache]:
        if self.registry is None:
            raise RuntimeError("LangPolicyLogitsProcessor: LLM_LANG_POLICY_DIR not configured")
        eng = self.registry.get(profile)
        key = (id(eng), profile)
        dc = self._dev_cache.get(key)
        if dc is None:
            dc = DeviceProfileCache(eng, self.device, self.registry.manifest.eos_ids)
            self._dev_cache[key] = dc
        return eng, dc

    def _make_req_state(self, params: Any, output_token_ids: list[int]) -> _ReqPolicyState | None:
        extra = getattr(params, "extra_args", None) or {}
        if not isinstance(extra, dict):
            return None
        profile = extra.get("lang_policy_profile")
        if not profile:
            return None
        eng, dc = self._get_device_cache(str(profile))
        raw_max = extra["lang_policy_max_tokens"] if "lang_policy_max_tokens" in extra else getattr(params, "max_tokens", None)
        max_toks = parse_max_tokens(raw_max, fallback=4096)
        mthr_delta = float(extra.get("lang_policy_mthr_delta", 2.0))
        mthr_margin = float(extra.get("lang_policy_mthr_margin", 0.5))
        if not np.isfinite(mthr_delta) or mthr_delta < 0.0 or not np.isfinite(mthr_margin) or mthr_margin < 0.0:
            raise ValueError("invalid MTHR params")
        t_open, t_close = parse_tool_pair(
            extra.get("lang_policy_tool_open_id"), extra.get("lang_policy_tool_close_id"), eng.vocab_size, dc.eos_set
        )
        ea = tuple(int(x) for x in (extra.get("lang_policy_extra_allow") or ()) if 0 <= int(x) < eng.vocab_size)
        st = _ReqPolicyState(
            profile=str(profile), engine=eng, cache=dc, output_token_ids=output_token_ids,
            initial_max_tokens=max_toks, remaining=max_toks,
            mthr_delta=mthr_delta, mthr_margin=mthr_margin,
            tool_open_id=t_open, tool_close_id=t_close, extra_allow=ea,
        )
        self._reconcile(st)
        return st

    def _reconcile(self, st: _ReqPolicyState) -> None:
        """Advance DFA + CH_TOOL + budget on monotonic appends; replay cleanly on any retraction or suffix replacement."""
        out = st.output_token_ids
        cur_len = len(out)
        prev_len = len(st.consumed)
        if cur_len < prev_len or (prev_len > 0 and out[:prev_len] != st.consumed):
            st.dfa_state = 0
            st.channel = CHAN_VIS
            st.remaining = st.initial_max_tokens
            st.consumed.clear()
            st.error = None
            prev_len = 0
        if st.error is not None:
            return
        for idx in range(prev_len, cur_len):
            tok = int(out[idx])
            try:
                st.dfa_state, st.channel, st.remaining = step_committed_token(
                    st.engine, st.dfa_state, st.channel, st.remaining, tok,
                    st.tool_open_id, st.tool_close_id, st.extra_allow,
                    st.cache.eos_set, st.cache.normal_byte_np,
                )
            except RuntimeError as exc:
                st.error = str(exc)
                return
            st.consumed.append(tok)

    def update_state(self, batch_update: Any) -> None:
        if batch_update is None:
            return
        # Upstream vLLM V1 contract order: 1. removed -> 2. added -> 3. moved (sequential, immediate!)
        for idx in getattr(batch_update, "removed", ()):
            self._req_states.pop(idx, None)
        for item in getattr(batch_update, "added", ()):
            idx, params = item[0], item[1]
            out_ids = item[3] if len(item) >= 4 else item[2]
            req_st = self._make_req_state(params, out_ids)
            if req_st is not None:
                self._req_states[idx] = req_st
            else:
                self._req_states.pop(idx, None)
        for item in getattr(batch_update, "moved", ()):
            src, dst = item[0], item[1]
            direction = item[2] if len(item) > 2 else None
            dir_name = getattr(direction, "name", str(direction)) if direction is not None else "UNIDIRECTIONAL"
            if "SWAP" in dir_name:
                s_val = self._req_states.pop(src, None)
                d_val = self._req_states.pop(dst, None)
                if s_val is not None:
                    self._req_states[dst] = s_val
                if d_val is not None:
                    self._req_states[src] = d_val
            else:
                s_val = self._req_states.pop(src, None)
                if s_val is not None:
                    self._req_states[dst] = s_val
                else:
                    self._req_states.pop(dst, None)

    def apply(self, logits: Any) -> Any:
        if not self._req_states:
            return logits
        assert torch is not None
        n_rows = int(logits.shape[0])
        for row_idx, st in self._req_states.items():
            if row_idx >= n_rows:
                continue
            self._reconcile(st)
            if st.error is not None:
                raise RuntimeError(f"llm-lang-output request row {row_idx} failed: {st.error}")
            self.stats["apply_rows"] += 1
            if st.channel == CHAN_TOOL:
                self.stats["tool_rows"] += 1
            try:
                fb, mt = apply_row_policy(
                    logits[row_idx], st.engine, st.cache,
                    st.dfa_state, st.channel, st.remaining,
                    st.mthr_delta, st.mthr_margin,
                    st.tool_open_id, st.tool_close_id, st.extra_allow,
                )
            except RuntimeError as exc:
                raise RuntimeError(f"llm-lang-output row {row_idx}: {exc}") from exc
            if fb:
                self.stats["forbid_top1_blocked"] += 1
            if mt:
                self.stats["mthr_triggered"] += 1
        return logits
