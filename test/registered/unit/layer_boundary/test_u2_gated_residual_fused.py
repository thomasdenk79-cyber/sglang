# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Closed CPU contract test for ``GatedResidualState.attn_fused`` (U2-owned).

The REF companion rewrite of ``test_gated_residual_ops.py`` cannot run at
this head: it imports ``_PendingHCCombine`` from ``sglang.srt.models.
qwen4_exp``, an A05-owned symbol that is not on the ref yet (recorded
carry, do not land that hunk before its producer). This test covers only
the landed production behavior - the fused attn-combine-then-mix fast
path, its two fallbacks, and the default-inert carry - with plain
callables and no model imports.
"""

import unittest

from sglang.srt.layers.layer_boundary.residual.gated import GatedResidualState
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HIDDEN = object()
RESIDUAL = object()
NORMED0 = object()
GATE_PARTIALS0 = object()


def _state(attn_fused=None):
    calls = {"attn_combine": [], "ffn_mix": [], "attn_mix": [], "expand": []}

    def expand(x):
        calls["expand"].append(x)
        return x

    def attn_mix(residual):
        calls["attn_mix"].append(residual)
        raise AssertionError("attn_mix must not run in these cases")

    def ffn_mix(residual):
        calls["ffn_mix"].append(residual)
        return "mixed", (residual, "normed1", "partials1")

    def attn_combine(hidden_states, residuals):
        calls["attn_combine"].append((hidden_states, residuals))
        return "combined"

    state = GatedResidualState(
        expand=expand,
        attn_mix=attn_mix,
        ffn_mix=ffn_mix,
        attn_combine=attn_combine,
        ffn_combine=lambda h, r: "ffn",
        attn_fused=attn_fused,
        normed=NORMED0,
        gate_partials=GATE_PARTIALS0,
    )
    return state, calls


class GatedResidualFusedTest(unittest.TestCase):
    def test_fused_success_returns_mixed_and_updates_state(self):
        seen = []

        def fused(hidden_states, residuals):
            seen.append((hidden_states, residuals))
            return "fused_mixed", ("fused_residual", "fused_normed", "fused_partials")

        state, calls = _state(attn_fused=fused)
        out = state.update_and_read_ffn_input(HIDDEN, RESIDUAL)

        # The fused callback saw the pre-update coefficient tuple exactly once,
        # and the unfused callables were never consulted.
        self.assertEqual(seen, [(HIDDEN, (RESIDUAL, NORMED0, GATE_PARTIALS0))])
        self.assertEqual(calls["attn_combine"], [])
        self.assertEqual(calls["ffn_mix"], [])
        # The fused return is handed through and its residual tuple is adopted.
        self.assertEqual(out, ("fused_mixed", "fused_residual"))
        self.assertEqual(state.normed, "fused_normed")
        self.assertEqual(state.gate_partials, "fused_partials")

    def test_fallbacks_take_the_unfused_path(self):
        # (a) No callback: the ordinary combine-then-read sequence runs.
        state, calls = _state()
        out = state.update_and_read_ffn_input(HIDDEN, RESIDUAL)
        self.assertEqual(calls["attn_combine"], [(HIDDEN, (RESIDUAL, NORMED0, GATE_PARTIALS0))])
        self.assertEqual(calls["ffn_mix"], ["combined"])
        self.assertEqual(out, ("mixed", "combined"))
        self.assertEqual(state.normed, "normed1")
        self.assertEqual(state.gate_partials, "partials1")

        # (b) Callback set but a separate norm: the fused fast path declines
        # (the unfused continuation of that case is the pre-existing
        # _read(out_norm) NotImplementedError contract, not fused behavior).
        def never(x, y):  # pragma: no cover - must not run
            raise AssertionError("fused callback must not run with out_norm")

        state, _calls = _state(attn_fused=never)
        self.assertIsNone(state.attn_combine_then_mix(HIDDEN, RESIDUAL, "norm-sep"))

    def test_default_state_is_inert_and_carries_no_fused_callback(self):
        # Default construction keeps attn_fused unset: the fused entry point
        # returns None without invoking anything, so a default boot behaves
        # exactly like before the fast path existed.
        state, calls = _state()
        self.assertIsNone(state.attn_fused)
        self.assertIsNone(state.attn_combine_then_mix(HIDDEN, RESIDUAL, None))
        self.assertEqual(calls["attn_combine"], [])
        self.assertEqual(calls["ffn_mix"], [])
        # facts() declares the residual ops for unbuilt layers with the fused
        # slot explicitly None (the landed carry).
        ops = GatedResidualState.facts(attn_reads_every_row=True)
        self.assertIsNotNone(ops)


if __name__ == "__main__":
    unittest.main()
