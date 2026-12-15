"""Shared device-resident mask cache, native-exact transition replay, and MTHR row masking for vLLM V1 & SGLang."""
from __future__ import annotations
import os
from typing import Any
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from ..engine import CHAN_THINK, CHAN_TOOL, CHAN_VIS, INVALID_STATE, STATUS_OK, NativePolicySession, PolicyEngine


def resolve_table_dir(table_dir: str | None = None) -> str | None:
    return (
        table_dir
        or os.environ.get("LLM_LANG_POLICY_DIR")
        or os.environ.get("LLAMA_LANG_POLICY_DIR")
        or os.environ.get("STRATA_Q4LP_DIR")
    )


def parse_max_tokens(raw: Any, fallback: int = 4096) -> int:
    val = fallback if raw is None else int(raw)
    if val < 0:
        raise ValueError(f"max_tokens must be >= 0, got {val}")
    return val


def parse_tool_pair(
    t_open: Any,
    t_close: Any,
    vocab_size: int,
    eos_set: frozenset[int],
) -> tuple[int | None, int | None]:
    if t_open is None or t_close is None:
        return None, None
    op, cl = int(t_open), int(t_close)
    if 0 <= op < vocab_size and 0 <= cl < vocab_size and op != cl and op not in eos_set and cl not in eos_set:
        return op, cl
    return None, None


def detect_turn_initial_channel(
    prompt_ids: Any,
    t_open: int | None,
    t_close: int | None,
    th_open: int | None,
    th_close: int | None,
    turn_start_tok: int | None = None,
) -> int:
    """Engine-side single source of truth: forward scan of the CURRENT assistant turn (after last turn_start_tok)
    to determine initial channel (CHAN_VIS / CHAN_THINK / forced CHAN_TOOL)."""
    if not prompt_ids:
        return CHAN_VIS
    ids = [int(x) for x in prompt_ids]
    start = 0
    if turn_start_tok is not None and turn_start_tok >= 0:
        marker = int(turn_start_tok)
        for i in range(len(ids) - 1, -1, -1):
            if ids[i] == marker:
                start = i + 1
                break
    has_think = th_open is not None and th_close is not None and th_open != th_close
    has_tool = t_open is not None and t_close is not None and t_open != t_close
    ch = CHAN_VIS
    for tok in ids[start:]:
        if ch == CHAN_VIS:
            if has_think and tok == th_open:
                ch = CHAN_THINK
            elif has_tool and tok == t_open:
                ch = CHAN_TOOL
        elif ch == CHAN_THINK:
            if has_think and tok == th_close:
                ch = CHAN_VIS
        elif ch == CHAN_TOOL:
            if has_tool and tok == t_close:
                ch = CHAN_VIS
    return ch


def detect_start_in_think(
    prompt_ids: Any,
    think_open_id: int | None,
    think_close_id: int | None,
    turn_start_tok: int | None = None,
) -> bool:
    """Engine-side single source of truth: True iff current turn ends inside an unclosed <think>."""
    return detect_turn_initial_channel(prompt_ids, None, None, think_open_id, think_close_id, turn_start_tok) == CHAN_THINK


def make_native_session(
    eng: PolicyEngine,
    *,
    max_tokens: int,
    mthr_delta: float,
    mthr_margin: float,
    t_open: int | None,
    t_close: int | None,
    extra_allow: tuple[int, ...],
    th_open: int | None,
    th_close: int | None,
    start_in_think: bool = False,
    initial_channel: int | None = None,
    tool_protect_body: bool = False,
    think_min_vis_reserve: int = 0,
    think_allow_tool: bool = False,
    think_allow_eos: bool = False,
) -> NativePolicySession:
    if think_min_vis_reserve != 0 or think_allow_tool or think_allow_eos:
        raise ValueError("retired think options (min_vis_reserve/allow_tool/allow_eos) are unsupported in v0.1")
    sess = NativePolicySession(
        eng,
        max_tokens=max_tokens,
        mthr_delta=mthr_delta,
        mthr_margin=mthr_margin,
        tool_open_id=t_open,
        tool_close_id=t_close,
        tool_protect_body=tool_protect_body,
        extra_allow=extra_allow,
    )
    eff_ch = initial_channel if initial_channel is not None else (CHAN_THINK if start_in_think else CHAN_VIS)
    if th_open is not None and th_close is not None:
        sess.configure_think(
            th_open,
            th_close,
            start_in_think=(eff_ch == CHAN_THINK),
        )
    if eff_ch == CHAN_TOOL and t_open is not None and t_close is not None:
        sess.set_initial_channel(CHAN_TOOL)
    return sess


class DeviceProfileCache:
    """Device-resident Boolean masks for a single PolicyEngine instance."""

    def __init__(self, engine: PolicyEngine, device: Any, eos_ids: tuple[int, ...] | list[int] = ()):
        assert torch is not None
        self.engine = engine
        self.device = device
        self.vocab_size = engine.vocab_size
        self.num_roots = engine.num_roots
        self.eos_set: frozenset[int] = frozenset(int(e) for e in eos_ids if 0 <= int(e) < engine.vocab_size)
        root_np = np.stack([engine.valid_bool_mask(r, 0) for r in range(engine.num_roots)], axis=0)
        self.root_complete = torch.from_numpy(root_np).to(device=device, dtype=torch.bool)
        self.complete_only = torch.from_numpy(engine.complete_only_bool_mask()).to(device=device, dtype=torch.bool)
        self.target_script = torch.from_numpy(engine.target_script_bool_mask()).to(device=device, dtype=torch.bool)
        self.normal_byte_np = engine.normal_byte_bool_mask()
        self.normal_byte = torch.from_numpy(self.normal_byte_np).to(device=device, dtype=torch.bool)
        self._partial_cache: dict[tuple[int, int], Any] = {}
        self._tool_cache: dict[tuple[int, int, tuple[int, ...]], Any] = {}

    def _on_device(self, t: Any, device: Any) -> Any:
        return t if t.device == device else t.to(device)

    def get_allowed_mask(self, state: int, rem_after: int, device: Any) -> Any:
        assert torch is not None
        capped = min(rem_after, self.engine.max_closing_dist)
        if state < self.num_roots and (capped == 0 or self.engine.root_partial_edge_count == 0):
            return self._on_device(self.root_complete[state], device)
        key = (state, capped)
        m = self._partial_cache.get(key)
        if m is None:
            m = torch.from_numpy(self.engine.valid_bool_mask(state, capped)).to(device=self.device, dtype=torch.bool)
            self._partial_cache[key] = m
        return self._on_device(m, device)

    def get_tool_mask(
        self,
        rem_after: int,
        t_open: int,
        t_close: int,
        extra_allow: tuple[int, ...],
        device: Any,
    ) -> Any:
        assert torch is not None
        if rem_after == 0:
            m = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
            m[t_close] = True
            return m
        key = (t_open, t_close, extra_allow)
        m = self._tool_cache.get(key)
        if m is None:
            m = self.normal_byte.clone()
            for tid in extra_allow:
                if 0 <= tid < self.vocab_size:
                    m[tid] = True
            m[t_close] = True
            for eid in self.eos_set:
                m[eid] = False
            m[t_open] = False
            self._tool_cache[key] = m
        return self._on_device(m, device)


def step_committed_token(
    eng: PolicyEngine,
    dfa_state: int,
    channel: int,
    remaining: int,
    tok: int,
    t_open: int | None,
    t_close: int | None,
    extra_allow: tuple[int, ...],
    eos_set: frozenset[int],
    normal_byte_np: np.ndarray,
) -> tuple[int, int, int]:
    """Advance (dfa_state, channel, remaining) by one token with exact native PolicySession::accept_token parity."""
    if remaining <= 0:
        raise RuntimeError("budget_exceeded")
    if not (0 <= tok < eng.vocab_size):
        raise RuntimeError(f"rejected_commit_token_{tok}")
    rem_after = remaining - 1

    if channel == CHAN_TOOL:
        if t_open is None or t_close is None:
            raise RuntimeError(f"rejected_commit_token_{tok}")
        if tok in eos_set or tok == t_open:
            raise RuntimeError(f"rejected_commit_token_{tok}")
        if rem_after == 0:
            if tok != t_close:
                raise RuntimeError(f"rejected_commit_token_{tok}")
            return 0, CHAN_VIS, 0
        if tok == t_close:
            return 0, CHAN_VIS, rem_after
        if not (bool(normal_byte_np[tok]) or tok in extra_allow):
            raise RuntimeError(f"rejected_commit_token_{tok}")
        return dfa_state, CHAN_TOOL, rem_after

    # CHAN_VIS
    if t_open is not None and t_close is not None:
        if tok == t_open:
            if dfa_state >= eng.num_roots or rem_after < 1:
                raise RuntimeError(f"rejected_commit_token_{tok}")
            return 0, CHAN_TOOL, rem_after
        if tok == t_close:
            raise RuntimeError(f"rejected_commit_token_{tok}")
    if tok in eos_set:
        if dfa_state >= eng.num_roots:
            raise RuntimeError(f"rejected_commit_token_{tok}")
        return dfa_state, CHAN_VIS, rem_after
    if dfa_state < eng.num_roots and tok in extra_allow and not eng.is_allowed(dfa_state, tok, rem_after):
        return 0, CHAN_VIS, rem_after
    nxt = eng.advance_token(dfa_state, tok)
    if nxt == INVALID_STATE or eng.closing_distance(nxt) > rem_after:
        raise RuntimeError(f"rejected_commit_token_{tok}")
    return nxt, CHAN_VIS, rem_after


def apply_row_policy(
    row: Any,
    eng: PolicyEngine,
    dc: DeviceProfileCache,
    dfa_state: int,
    channel: int,
    remaining: int,
    mthr_delta: float,
    mthr_margin: float,
    t_open: int | None,
    t_close: int | None,
    extra_allow: tuple[int, ...],
    *,
    complete_only: bool = False,
) -> tuple[bool, bool]:
    """In-place fail-closed masking + native-parity MTHR on a single 1-D logit row.
    Returns (forbid_top1_blocked, mthr_triggered)."""
    assert torch is not None
    v_dim = int(row.shape[0])
    V = eng.vocab_size
    if v_dim < V:
        raise RuntimeError(f"vocab_size_mismatch: logits width {v_dim} < policy vocab {V}")
    if not complete_only and remaining <= 0:
        raise RuntimeError("budget_exceeded")

    ninf = float("-inf")
    rem_after = 0 if complete_only else (remaining - 1)
    row_v = row[:V]
    is_tool = (not complete_only) and (channel == CHAN_TOOL)

    if complete_only:
        allowed = dc._on_device(dc.complete_only, row.device)
        dfa_state = 0
    elif is_tool:
        if t_open is None or t_close is None:
            raise RuntimeError("empty_support")
        allowed = dc.get_tool_mask(rem_after, t_open, t_close, extra_allow, row.device)
    else:
        allowed = dc.get_allowed_mask(dfa_state, rem_after, row.device)
        at_root = dfa_state < eng.num_roots
        need_clone = (at_root and bool(extra_allow)) or (t_open is not None and t_close is not None)
        if need_clone:
            allowed = allowed.clone()
            if at_root:
                for tid in extra_allow:
                    if 0 <= tid < V:
                        allowed[tid] = True
            if t_open is not None and t_close is not None:
                allowed[t_open] = bool(at_root and rem_after >= 1)
                allowed[t_close] = False

    # Fixed-shape NaN / +inf / finite-support checks (applied to BOTH CHAN_VIS and CHAN_TOOL!)
    ninf_t = torch.tensor(ninf, dtype=row_v.dtype, device=row.device)
    allowed_nonfinite = allowed & (torch.isnan(row_v) | torch.isposinf(row_v))
    if bool(allowed_nonfinite.any().item()):
        raise RuntimeError("non_finite_logit")
    allowed_finite = allowed & torch.isfinite(row_v)
    if not bool(allowed_finite.any().item()):
        raise RuntimeError("empty_support")

    forbid_blocked = False
    mthr_fired = False
    if not is_tool:
        nb = dc._on_device(dc.normal_byte, row.device)
        forbid_finite = (~allowed) & nb & torch.isfinite(row_v)
        if bool(forbid_finite.any().item()):
            max_valid = torch.where(allowed_finite, row_v, ninf_t).max()
            max_forbid = torch.where(forbid_finite, row_v, ninf_t).max()
            if bool((max_forbid > max_valid).item()):
                forbid_blocked = True
                if mthr_delta > 0.0 and dfa_state < eng.num_roots and bool((max_forbid > max_valid + mthr_margin).item()):
                    mthr_fired = True

    row_v.masked_fill_(~allowed, ninf)
    if V < v_dim:
        row[V:].fill_(ninf)

    if mthr_fired:
        ts_mask = dc._on_device(dc.target_script, row.device)
        root_mask = dc._on_device(dc.root_complete[dfa_state], row.device)
        boost_mask = allowed & root_mask & ts_mask & torch.isfinite(row_v)
        fmax = float(torch.finfo(row_v.dtype).max) if row_v.is_floating_point() else float("inf")
        boosted = torch.clamp(row_v + mthr_delta, max=fmax)
        row_v.copy_(torch.where(boost_mask, boosted, row_v))

    return forbid_blocked, mthr_fired


def apply_row_policy_session(
    row: Any,
    sess: NativePolicySession,
    dc: DeviceProfileCache,
    mthr_delta: float,
    mthr_margin: float,
    *,
    has_extra_or_channels: bool = True,
) -> tuple[bool, bool]:
    """In-place fail-closed masking + native-parity MTHR backed by native PolicySession (single source of truth)."""
    assert torch is not None
    eng = sess.engine
    v_dim = int(row.shape[0])
    V = eng.vocab_size
    if v_dim < V:
        raise RuntimeError(f"vocab_size_mismatch: logits width {v_dim} < policy vocab {V}")
    dfa_state, channel, remaining, _ = sess.state()
    if remaining <= 0:
        raise RuntimeError("budget_exceeded")

    ninf = float("-inf")
    row_v = row[:V]
    is_passthrough = channel in (CHAN_TOOL, CHAN_THINK)

    if not is_passthrough and not has_extra_or_channels:
        allowed = dc.get_allowed_mask(dfa_state, remaining - 1, row.device)
    else:
        allowed = torch.from_numpy(sess.valid_bool_mask()).to(device=row.device, dtype=torch.bool)

    ninf_t = torch.tensor(ninf, dtype=row_v.dtype, device=row.device)
    allowed_nonfinite = allowed & (torch.isnan(row_v) | torch.isposinf(row_v))
    if bool(allowed_nonfinite.any().item()):
        raise RuntimeError("non_finite_logit")
    allowed_finite = allowed & torch.isfinite(row_v)
    if not bool(allowed_finite.any().item()):
        raise RuntimeError("empty_support")

    forbid_blocked = False
    mthr_fired = False
    if not is_passthrough:
        nb = dc._on_device(dc.normal_byte, row.device)
        forbid_finite = (~allowed) & nb & torch.isfinite(row_v)
        if bool(forbid_finite.any().item()):
            max_valid = torch.where(allowed_finite, row_v, ninf_t).max()
            max_forbid = torch.where(forbid_finite, row_v, ninf_t).max()
            if bool((max_forbid > max_valid).item()):
                forbid_blocked = True
                if mthr_delta > 0.0 and dfa_state < eng.num_roots and bool((max_forbid > max_valid + mthr_margin).item()):
                    mthr_fired = True

    row_v.masked_fill_(~allowed, ninf)
    if V < v_dim:
        row[V:].fill_(ninf)

    if mthr_fired:
        ts_mask = dc._on_device(dc.target_script, row.device)
        root_mask = dc._on_device(dc.root_complete[dfa_state], row.device)
        boost_mask = allowed & root_mask & ts_mask & torch.isfinite(row_v)
        fmax = float(torch.finfo(row_v.dtype).max) if row_v.is_floating_point() else float("inf")
        boosted = torch.clamp(row_v + mthr_delta, max=fmax)
        row_v.copy_(torch.where(boost_mask, boosted, row_v))

    return forbid_blocked, mthr_fired
