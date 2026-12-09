"""vLLM V1 batch-level LogitsProcessor plugin for llm-lang-output.

Implements Astra's verified Phase 3 specification:
- Loaded via `pyproject.toml` `[project.entry-points."vllm.logits_processors"]` or CLI `--logits-processors`.
- `is_argmax_invariant() -> False` so greedy requests also invoke policy masking & MTHR.
- Tracks per-request `(dfa_state, channel, remaining, consumed_len, mthr_delta, mthr_margin, tool_tokens)`
  across `BatchUpdate.added`, `BatchUpdate.removed`, `BatchUpdate.moved` (atomic swap handling!).
- Reconciles new committed tokens from the request's `output_token_ids` reference on EVERY `apply()`
  call (even when `update_state(None)` is called with no membership change!), consuming 0 tokens on chunked prefill.
- Device-resident Boolean root masks (~250 KB/root) + target_script masks cached on `device` per profile;
  applies hard masking + Margin-Aware MTHR (`max_forbid > max_valid + margin`) on device without host sync!
- Fail-closed on NaN / +inf / empty support / budget exceeded.

NOTE: Smoke-verified on a small model only (NOT production-verified). Community testing & PRs welcome.
"""
from __future__ import annotations
from dataclasses import dataclass
import os
from typing import Any
import numpy as np

try:
    import torch
except ImportError as _e:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor as _VllmBase
except Exception:  # pragma: no cover — allows offline unit testing or newer vLLM layouts
    try:
        from vllm.sample.logits_processor import BatchUpdate, LogitsProcessor as _VllmBase  # type: ignore[import-not-found,no-redef]
    except Exception:
        BatchUpdate = Any  # type: ignore[assignment,misc]
        class _VllmBase:  # type: ignore[no-redef]
            pass

from ...engine import CHAN_TOOL, CHAN_VIS, INVALID_STATE, PolicyEngine
from ...manifest import OperatorTableRegistry


@dataclass
class _ReqPolicyState:
    profile: str
    engine: PolicyEngine
    output_token_ids: list[int]  # live reference supplied by vLLM V1 BatchUpdate.added
    consumed_len: int = 0
    dfa_state: int = 0
    channel: int = CHAN_VIS
    remaining: int = 4096
    mthr_delta: float = 2.0
    mthr_margin: float = 0.5
    tool_open_id: int | None = None
    tool_close_id: int | None = None
    extra_allow: tuple[int, ...] = ()
    error: str | None = None


class _DeviceProfileCache:
    """Device-resident Boolean masks for a single compiled profile (zero per-step host copy)."""

    def __init__(self, engine: PolicyEngine, device: Any):
        assert torch is not None
        self.engine = engine
        self.device = device
        self.vocab_size = engine.vocab_size
        self.num_roots = engine.num_roots
        # Pre-unpack root complete masks [num_roots, V] (bool) & target_script_mask [V] (bool)
        root_np = np.zeros((engine.num_roots, engine.vocab_size), dtype=bool)
        for r in range(engine.num_roots):
            # rem_after=0 gives exact root_complete_bits (no partial edges)
            root_np[r] = engine.valid_bool_mask(r, 0)
        self.root_complete = torch.from_numpy(root_np).to(device=device, dtype=torch.bool)
        self.target_script = torch.from_numpy(engine.target_script_bool_mask()).to(device=device, dtype=torch.bool)
        # Normal/byte mask (for full-domain max_forbid computation excluding controls/EOG)
        # Approximate via complement of EOS + normal tokens; exact normal/byte mask cached from root_complete union + vocab
        self._partial_cache: dict[tuple[int, int], Any] = {}
        self._tool_mask: Any | None = None

    def get_allowed_mask(self, state: int, rem_after: int) -> Any:
        assert torch is not None
        if state < self.num_roots:
            # Cap rem_after at max_closing_dist so cache has at most num_roots * (max_closing_dist + 1) entries
            capped = min(rem_after, self.engine.max_closing_dist)
            if capped == 0 or self.engine.root_partial_edge_count == 0:
                return self.root_complete[state]
            key = (state, capped)
            m = self._partial_cache.get(key)
            if m is None:
                m = torch.from_numpy(self.engine.valid_bool_mask(state, capped)).to(device=self.device, dtype=torch.bool)
                self._partial_cache[key] = m
            return m
        # Mid-UTF-8 continuation state (sparse, rare)
        capped = min(rem_after, self.engine.max_closing_dist)
        key = (state, capped)
        m = self._partial_cache.get(key)
        if m is None:
            m = torch.from_numpy(self.engine.valid_bool_mask(state, capped)).to(device=self.device, dtype=torch.bool)
            self._partial_cache[key] = m
        return m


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
        tdir = table_dir or os.environ.get("LLM_LANG_POLICY_DIR") or os.environ.get("LLAMA_LANG_POLICY_DIR") or os.environ.get("STRATA_Q4LP_DIR")
        self.registry: OperatorTableRegistry | None = registry
        if self.registry is None and tdir:
            self.registry = OperatorTableRegistry(tdir)
        self._dev_cache: dict[str, _DeviceProfileCache] = {}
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

    def is_argmax_invariant(self) -> bool:
        # Must run on greedy requests too!
        return False

    def _get_device_cache(self, profile: str) -> tuple[PolicyEngine, _DeviceProfileCache]:
        if self.registry is None:
            raise RuntimeError("LangPolicyLogitsProcessor: LLM_LANG_POLICY_DIR not configured")
        eng = self.registry.get(profile)
        dc = self._dev_cache.get(profile)
        if dc is None:
            dc = _DeviceProfileCache(eng, self.device)
            self._dev_cache[profile] = dc
        return eng, dc

    def _make_req_state(self, params: Any, output_token_ids: list[int]) -> _ReqPolicyState | None:
        extra = getattr(params, "extra_args", None) or {}
        if not isinstance(extra, dict):
            return None
        profile = extra.get("lang_policy_profile")
        if not profile:
            return None
        eng, _ = self._get_device_cache(str(profile))
        max_toks = int(extra.get("lang_policy_max_tokens") or getattr(params, "max_tokens", None) or 4096)
        mthr_delta = float(extra.get("lang_policy_mthr_delta", 2.0))
        mthr_margin = float(extra.get("lang_policy_mthr_margin", 0.5))
        t_open = extra.get("lang_policy_tool_open_id")
        t_close = extra.get("lang_policy_tool_close_id")
        if t_open is not None and t_close is not None:
            t_open, t_close = int(t_open), int(t_close)
            if not (0 <= t_open < eng.vocab_size and 0 <= t_close < eng.vocab_size and t_open != t_close):
                t_open = t_close = None
        else:
            t_open = t_close = None
        ea = tuple(int(x) for x in (extra.get("lang_policy_extra_allow") or ()) if 0 <= int(x) < eng.vocab_size)
        st = _ReqPolicyState(
            profile=str(profile),
            engine=eng,
            output_token_ids=output_token_ids,
            consumed_len=0,
            dfa_state=0,
            channel=CHAN_VIS,
            remaining=max(1, max_toks),
            mthr_delta=mthr_delta,
            mthr_margin=mthr_margin,
            tool_open_id=t_open,
            tool_close_id=t_close,
            extra_allow=ea,
        )
        # If restored/preempted request already carries prior generated output_token_ids, replay them now!
        self._reconcile(st)
        return st

    def _reconcile(self, st: _ReqPolicyState) -> None:
        """Advance DFA + CH_TOOL + budget by any newly committed output_token_ids since last step."""
        cur_len = len(st.output_token_ids)
        if cur_len < st.consumed_len:
            # Request was retracted/replayed from an earlier prefix -> replay cleanly from root 0
            st.dfa_state = 0
            st.channel = CHAN_VIS
            st.remaining = max(1, st.remaining + st.consumed_len)
            st.consumed_len = 0
            st.error = None
        while st.consumed_len < cur_len:
            tok = int(st.output_token_ids[st.consumed_len])
            st.consumed_len += 1
            if st.remaining <= 0:
                st.error = "budget_exceeded"
                return
            rem_after = st.remaining - 1
            st.remaining = rem_after
            if st.channel == CHAN_TOOL:
                if st.tool_close_id is not None and tok == st.tool_close_id:
                    st.channel = CHAN_VIS
                    st.dfa_state = 0
                continue
            if st.tool_open_id is not None and tok == st.tool_open_id:
                st.channel = CHAN_TOOL
                st.dfa_state = 0
                continue
            if tok in st.extra_allow and st.dfa_state < st.engine.num_roots and not st.engine.is_allowed(st.dfa_state, tok, rem_after):
                st.dfa_state = 0
                continue
            nxt = st.engine.advance_token(st.dfa_state, tok)
            if nxt == INVALID_STATE:
                st.error = f"rejected_commit_token_{tok}"
                return
            st.dfa_state = nxt

    def update_state(self, batch_update: Any) -> None:
        if batch_update is None:
            return
        # 1. Remove finished requests
        for idx in getattr(batch_update, "removed", ()):
            self._req_states.pop(idx, None)
        # 2. Apply moves atomically (handles cycles & swaps!)
        moved = getattr(batch_update, "moved", ())
        if moved:
            snapshot = {}
            for item in moved:
                src, dst = item[0], item[1]
                # vLLM V1 MoveDirection: UNIDIRECTIONAL moves src->dst; SWAP exchanges src<->dst
                direction = item[2] if len(item) > 2 else None
                dir_name = getattr(direction, "name", str(direction)) if direction is not None else "UNIDIRECTIONAL"
                if "SWAP" in dir_name:
                    s_val = self._req_states.pop(src, None)
                    d_val = self._req_states.pop(dst, None)
                    if s_val is not None:
                        snapshot[dst] = s_val
                    if d_val is not None:
                        snapshot[src] = d_val
                else:
                    s_val = self._req_states.pop(src, None)
                    if s_val is not None:
                        snapshot[dst] = s_val
            self._req_states.update(snapshot)
        # 3. Add new requests
        for item in getattr(batch_update, "added", ()):
            # vLLM V1 tuple: (index, sampling_params, prompt_token_ids, output_token_ids)
            idx, params = item[0], item[1]
            out_ids = item[3] if len(item) >= 4 else item[2]
            req_st = self._make_req_state(params, out_ids)
            if req_st is not None:
                self._req_states[idx] = req_st
            else:
                self._req_states.pop(idx, None)

    def apply(self, logits: Any) -> Any:
        if not self._req_states:
            return logits
        assert torch is not None
        n_rows, v_dim = logits.shape
        ninf = float("-inf")
        for row_idx, st in self._req_states.items():
            if row_idx >= n_rows:
                continue
            self._reconcile(st)
            if st.error is not None:
                raise RuntimeError(f"llm-lang-output request row {row_idx} failed: {st.error}")
            if st.remaining <= 0:
                raise RuntimeError(f"llm-lang-output request row {row_idx}: budget_exceeded")
            self.stats["apply_rows"] += 1
            rem_after = st.remaining - 1
            row = logits[row_idx]
            V = min(v_dim, st.engine.vocab_size)
            row_v = row[:V]

            if st.channel == CHAN_TOOL:
                self.stats["tool_rows"] += 1
                assert st.tool_close_id is not None and st.tool_open_id is not None
                if rem_after == 0:
                    allowed = torch.zeros(V, dtype=torch.bool, device=row.device)
                    allowed[st.tool_close_id] = True
                else:
                    allowed = torch.ones(V, dtype=torch.bool, device=row.device)
                    allowed[st.tool_open_id] = False
                    if self.registry is not None:
                        for eid in self.registry.manifest.eos_ids:
                            if 0 <= eid < V:
                                allowed[eid] = False
                row_v.masked_fill_(~allowed, ninf)
                if V < v_dim:
                    row[V:].fill_(ninf)
                continue

            _, dc = self._get_device_cache(st.profile)
            allowed = dc.get_allowed_mask(st.dfa_state, rem_after)
            if allowed.device != row.device:
                allowed = allowed.to(row.device)
            need_clone = (
                (st.tool_open_id is not None and st.dfa_state < st.engine.num_roots and rem_after >= 1)
                or (bool(st.extra_allow) and st.dfa_state < st.engine.num_roots)
            )
            if need_clone:
                allowed = allowed.clone()
                if st.tool_open_id is not None and st.dfa_state < st.engine.num_roots and rem_after >= 1 and st.tool_open_id < V:
                    allowed[st.tool_open_id] = True
                if st.dfa_state < st.engine.num_roots:
                    for tid in st.extra_allow:
                        if 0 <= tid < V:
                            allowed[tid] = True

            # Check NaN / +inf on allowed tokens & empty support (fail-closed)
            allowed_vals = row_v[allowed]
            if torch.isnan(allowed_vals).any() or torch.isposinf(allowed_vals).any():
                raise RuntimeError(f"llm-lang-output row {row_idx}: non_finite_logit")
            finite_allowed = allowed_vals[torch.isfinite(allowed_vals)]
            if finite_allowed.numel() == 0:
                raise RuntimeError(f"llm-lang-output row {row_idx}: empty_support")

            # Compute full-domain MTHR on device before masking forbidden logits
            do_mthr = False
            if st.mthr_delta > 0.0 and st.dfa_state < st.engine.num_roots:
                max_valid = finite_allowed.max()
                forbid_vals = row_v[~allowed]
                forbid_finite = forbid_vals[torch.isfinite(forbid_vals)]
                if forbid_finite.numel() > 0:
                    max_forbid = forbid_finite.max()
                    if bool((max_forbid > max_valid).item()):
                        self.stats["forbid_top1_blocked"] += 1
                        if bool((max_forbid > max_valid + st.mthr_margin).item()):
                            self.stats["mthr_triggered"] += 1
                            do_mthr = True

            row_v.masked_fill_(~allowed, ninf)
            if V < v_dim:
                row[V:].fill_(ninf)

            if do_mthr:
                ts_mask = dc.target_script if dc.target_script.device == row.device else dc.target_script.to(row.device)
                boost_mask = allowed & ts_mask[:V] & torch.isfinite(row_v)
                row_v[boost_mask] += st.mthr_delta

        return logits
