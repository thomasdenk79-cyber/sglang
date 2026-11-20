"""Host-side invariants for the QSA compressed write plan.

The compressed write plan in ``qwen_sparse_attn_backend`` maps every row of a
forward batch onto block slots of ``token_slot_table``. Two of its rules were
enforced only by bare ``torch._assert_async`` calls on the device
(``_qsa_write_plan`` and ``_qsa_build_write_plan``). A device-side assert is
sticky and asynchronous: the 2026-11-20 rc2 crash under full KV was reported by
the next CUDA launch (flashinfer ``mxfp8_quantize_cute_dsl``,
``cudaErrorAssert`` 710) and named neither the broken rule nor the offending
row, so the event could not be attributed to QSA at all.

These helpers evaluate the extend-path rules on the batch's CPU mirrors *before*
any launch and return the offending rows, so the caller can log a
self-describing diagnostic.

Design notes:
    * No torch, no CUDA, no sglang imports here on purpose: the rules are pure
      integer arithmetic, which keeps them unit-testable on a CPU-only host.
    * Callers must pass host mirrors only (``forward_batch.seq_lens_cpu``,
      ``forward_batch.extend_seq_lens_cpu``). Reading a device tensor in this
      module would add a per-forward D2H sync to the hot path, which the
      surrounding code deliberately avoids.
    * The speculative (target-verify / draft-extend) path is not checked here:
      its row lengths come from device ``positions`` and there is no host mirror
      of them, so any rule would model rather than measure them. That path gets
      a parameter-only diagnostic at the device assert instead.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

__all__ = [
    "NEGATIVE_EXTEND",
    "NEGATIVE_PREFIX",
    "BLOCK_ALIGNMENT",
    "SLOT_OVERFLOW",
    "PLAN_CAPACITY",
    "PlanViolation",
    "extend_plan_violations",
    "format_violations",
    "guard_enabled",
    "guard_strict",
    "raisable",
    "verify_enabled",
]

NEGATIVE_EXTEND = "negative-extend-len"
NEGATIVE_PREFIX = "prefix-beyond-length"
BLOCK_ALIGNMENT = "prefix-not-group-aligned"
SLOT_OVERFLOW = "blocks-exceed-token-slot-row"
PLAN_CAPACITY = "compact-plan-exceeds-capacity"

# Rules the backend may fail fast on. PLAN_CAPACITY describes a coverage
# assumption the builder makes without checking it (entries past ``capacity``
# are dropped silently); raising on it could turn a silently incomplete plan
# into a new outage, so it stays report-only.
RAISABLE_RULES = frozenset(
    {NEGATIVE_EXTEND, NEGATIVE_PREFIX, BLOCK_ALIGNMENT, SLOT_OVERFLOW}
)

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class PlanViolation:
    """One row whose compressed write plan cannot be represented."""

    __slots__ = ("row", "rule", "seq_len", "extend_len", "prefix_len", "detail")

    def __init__(
        self,
        row: int,
        rule: str,
        seq_len: int,
        extend_len: Optional[int] = None,
        prefix_len: Optional[int] = None,
        detail: str = "",
    ) -> None:
        self.row = row
        self.rule = rule
        self.seq_len = seq_len
        self.extend_len = extend_len
        self.prefix_len = prefix_len
        self.detail = detail

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            f"PlanViolation(row={self.row}, rule={self.rule!r}, "
            f"seq_len={self.seq_len}, extend_len={self.extend_len}, "
            f"prefix_len={self.prefix_len}, detail={self.detail!r})"
        )

    def as_dict(self) -> dict:
        return {
            "row": self.row,
            "rule": self.rule,
            "seq_len": self.seq_len,
            "extend_len": self.extend_len,
            "prefix_len": self.prefix_len,
            "detail": self.detail,
        }


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def guard_enabled() -> bool:
    """Master switch for the host-side plan guard (``SGLANG_QSA_PLAN_GUARD``)."""
    return _flag("SGLANG_QSA_PLAN_GUARD", True)


def guard_strict() -> bool:
    """Fail fast on raisable violations (``SGLANG_QSA_PLAN_GUARD_STRICT``).

    Off by default so introducing the guard changed no behaviour on a running
    engine: a true violation still trips the device assert, and the log line
    names it either way. Turning it on converts that anonymous, sticky crash
    into a named Python error before any launch.
    """
    return _flag("SGLANG_QSA_PLAN_GUARD_STRICT", False)


def raisable(violations: Sequence[PlanViolation]) -> bool:
    """True when any violation names a rule the backend is allowed to raise on."""
    return any(v.rule in RAISABLE_RULES for v in violations)


def verify_enabled() -> bool:
    """Check the device plan invariants on the host (``SGLANG_QSA_PLAN_GUARD_VERIFY``).

    Off by default: it costs one D2H sync per write plan. A diagnostic run turns
    it on and gets a named ``AssertionError`` with the offending rows at the
    place the invariant is built, instead of a sticky ``cudaErrorAssert`` that
    the next unrelated launch reports.
    """
    return _flag("SGLANG_QSA_PLAN_GUARD_VERIFY", False)


def extend_plan_violations(
    seq_lens: Sequence[int],
    extend_lens: Sequence[int],
    *,
    compress_ratio: int,
    slot_width_blocks: int,
    capacity: Optional[int] = None,
) -> List[PlanViolation]:
    """Rows of an EXTEND batch whose compressed write plan cannot be built.

    Mirrors the two device guards plus the negative-prefix case neither guard
    names:

    * ``prefix_len = seq_len - extend_len`` must be non-negative and a multiple
      of ``compress_ratio``; a misaligned prefix would leave a shared group
      half-written (device guard ``prefix_lens % ratio == 0``).
    * ``end_blocks = seq_len // compress_ratio`` must fit one row of
      ``token_slot_table``, whose width is counted in blocks
      (device guard ``end_blocks * ratio <= token_slot_table.shape[1]``).
    * If ``capacity`` is given, the compacted plan must not exceed it; the
      builder drops entries past ``capacity`` silently, so this is report-only.

    Args:
        seq_lens: post-step token count per row, host mirror.
        extend_lens: newly computed tokens per row, host mirror, same length.
        compress_ratio: QSA group size (``indexer_compress_ratio``).
        slot_width_blocks: width of ``token_slot_table`` in blocks.
        capacity: compacted entry bound the builder allocated, or None to skip
            the capacity rule.

    Returns:
        One entry per violating row and rule; empty for a sound batch. Rows with
        ``seq_len == 0`` are DP/CUDA-graph padding and are skipped.
    """
    if compress_ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")
    rows = min(len(seq_lens), len(extend_lens))
    violations: List[PlanViolation] = []
    total_blocks = 0
    for row in range(rows):
        seq_len = int(seq_lens[row])
        extend_len = int(extend_lens[row])
        if seq_len == 0:
            # Padding row (DP token padding, idle batch); contributes no block.
            continue
        if extend_len < 0:
            violations.append(
                PlanViolation(
                    row,
                    NEGATIVE_EXTEND,
                    seq_len,
                    extend_len,
                    None,
                    f"extend_len={extend_len}",
                )
            )
            continue
        prefix_len = seq_len - extend_len
        if prefix_len < 0:
            violations.append(
                PlanViolation(
                    row,
                    NEGATIVE_PREFIX,
                    seq_len,
                    extend_len,
                    prefix_len,
                    f"seq_len={seq_len} < extend_len={extend_len}",
                )
            )
            continue
        if prefix_len % compress_ratio:
            violations.append(
                PlanViolation(
                    row,
                    BLOCK_ALIGNMENT,
                    seq_len,
                    extend_len,
                    prefix_len,
                    f"prefix_len={prefix_len} not a multiple of "
                    f"compress_ratio={compress_ratio}",
                )
            )
        end_blocks = seq_len // compress_ratio
        if end_blocks > slot_width_blocks:
            violations.append(
                PlanViolation(
                    row,
                    SLOT_OVERFLOW,
                    seq_len,
                    extend_len,
                    prefix_len,
                    f"end_blocks={end_blocks} exceeds token_slot_table width "
                    f"{slot_width_blocks}",
                )
            )
        total_blocks += max(end_blocks - prefix_len // compress_ratio, 0)
    if capacity is not None and total_blocks > capacity:
        violations.append(
            PlanViolation(
                -1,
                PLAN_CAPACITY,
                0,
                None,
                None,
                f"compact plan needs {total_blocks} entries, capacity={capacity}",
            )
        )
    return violations


def format_violations(
    violations: Sequence[PlanViolation], *, limit: int = 8
) -> str:
    """Compact one-line rendering for the log, ``limit`` rows at most."""
    parts = [
        "r{row}:{rule}(seq={seq},ext={ext},pre={pre}{extra})".format(
            row=v.row,
            rule=v.rule,
            seq=v.seq_len,
            ext=v.extend_len,
            pre=v.prefix_len,
            extra=("," + v.detail) if v.detail else "",
        )
        for v in violations[:limit]
    ]
    if len(violations) > limit:
        parts.append(f"...{len(violations) - limit} more")
    return " ".join(parts)
