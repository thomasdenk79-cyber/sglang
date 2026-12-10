"""CPU coverage for min_p in the native NEXTN (EAGLE) speculative target
distribution.

Ported behaviorally from T1 8230dfbfb6f (draft Penny PR #47, NEXTN-only;
donor 0fd0cd30dc6). The U2 consumers already exist: ``eagle_sample``'s dense
verify applies ``min_p_renorm_prob`` (sglang.srt.layers.sampling_renorm)
after top-k/top-p whenever the surviving rows need it, and the
surviving-slot facts in ``SamplingParamsPool.gather`` recompute
``need_min_p`` from the requests that remain after a filter, so the
donor's ScheduleBatch recompute and the sampler helper are already covered
by other owners. What is checkable without a device is the contract around
the kernels: the one ``target_probs`` tensor handed to
``tree_speculative_sampling_target_only``, which both the acceptance test
and the final/bonus draw consume. The EAGLE renorms are CPU stand-ins;
acceptance-rate numerics of a live run stay with the GPU spec suites.
Every test uses logits whose token order is NOT the probability order, so a
filter that kept the first k columns instead of the k largest values would
not pass by accident.
"""

import contextlib
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_utils import eagle_sample
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

VOCAB = 6
DRAFT_TOKEN_NUM = 2
BS = 2
ROWS = BS * DRAFT_TOKEN_NUM

# Rows 0/2 and 1/3 are the two requests' identical logits rows; the only thing
# that differs between the requests is their own min_p (0.0 vs 0.5). Every row
# is deliberately unsorted in token-id order: the largest logit sits at column
# 2 for the rows whose top-3 is (2, 4, 0).
LOGITS = torch.tensor(
    [
        [2.0, -1.0, 3.0, 0.5, 2.5, 1.0],
        [0.5, 2.5, 1.0, -1.0, 3.0, 0.0],
        [2.0, -1.0, 3.0, 0.5, 2.5, 1.0],
        [0.5, 2.5, 1.0, -1.0, 3.0, 0.0],
    ],
    dtype=torch.float32,
)
TEMPERATURES = torch.tensor([[1.0], [0.7]])
TOP_KS = torch.tensor([3, 3], dtype=torch.int32)
TOP_PS = torch.tensor([0.9, 0.9])
MIN_PS = torch.tensor([0.0, 0.5])
# The chain these numbers come from: this verify's renorms run top-p first
# and then top-k (the documented order of _apply_joint_top_k_top_p), and
# half of the surviving maximum cuts everything below the min_p. Request 0
# runs at temperature 1.0, request 1 at 0.7; rows 0/2 and rows 1/3 share
# their logits pattern across the requests.
EXPECTED_OPEN_ROW = torch.tensor([0.1863, 0.0, 0.5065, 0.0, 0.3072, 0.0])
EXPECTED_CUT_ROW = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
# Pattern 2 at T=1.0: top-p keeps four entries, top-k narrows to three.
EXPECTED_OPEN_ROW_2 = torch.tensor([0.0, 0.3482, 0.0777, 0.0, 0.5741, 0.0])
EXPECTED_CUT_ROW_2 = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
# The same two logits rows at request 1's temperature 0.7, unfiltered.
EXPECTED_OPEN_ROW_T07 = torch.tensor([0.1386, 0.0, 0.5783, 0.0, 0.2831, 0.0])
EXPECTED_OPEN_ROW_2_T07 = torch.tensor([0.0, 0.3287, 0.0, 0.0, 0.6713, 0.0])
# Same logits and same temperature, only the request's min_p differs: half
# the surviving maximum (0.5065) falls between the second and the third
# entry.
EXPECTED_CUT_ROW_SAME_TEMP = torch.tensor([0.0, 0.0, 0.6225, 0.0, 0.3775, 0.0])


def _reference_top_k_renorm(probs, top_ks):
    """Reference for the AOT kernel: keep the k LARGEST entries (not the
    first k columns), renormalize."""
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    ranks = torch.arange(probs.shape[-1], device=probs.device)
    kept = probs_sort * (ranks < top_ks.view(-1, 1))
    out = torch.zeros_like(probs).scatter_(-1, probs_idx, kept)
    return out / out.sum(dim=-1, keepdim=True)


def _reference_top_p_renorm(probs, top_ps):
    """Reference for the AOT kernel: keep the shortest prefix reaching
    top_p, renormalize."""
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    keep_sorted = (probs_sort.cumsum(dim=-1) - probs_sort) <= top_ps.view(-1, 1)
    keep = torch.zeros_like(probs, dtype=torch.bool).scatter_(
        -1, probs_idx, keep_sorted
    )
    out = probs * keep
    return out / out.sum(dim=-1, keepdim=True)


def _reference_min_p_renorm(probs, min_ps):
    """Independent min_p stage: drop p < min_p * max(p), renormalize."""
    keep = probs >= probs.amax(dim=-1, keepdim=True) * min_ps.view(-1, 1)
    out = probs * keep
    return out / out.sum(dim=-1, keepdim=True)


def _reference_target_probs(
    logits=LOGITS,
    temperatures=TEMPERATURES,
    top_ks=TOP_KS,
    top_ps=TOP_PS,
    min_ps=MIN_PS,
    apply_min_p=True,
):
    """The ordinary sampler's chain, per request, expanded over draft
    rows. (top-k and top-p commute for these k/p values; the reference
    spells out the sampler's order.)"""
    expand = lambda t: t.repeat_interleave(DRAFT_TOKEN_NUM, dim=0).to(  # noqa: E731
        torch.float32
    )
    probs = torch.softmax(logits / expand(temperatures), dim=-1)
    # This verify's renorm chain runs top-p before top-k (the documented
    # order of _apply_joint_top_k_top_p); the reference mirrors it.
    probs = _reference_top_p_renorm(probs, expand(top_ps))
    probs = _reference_top_k_renorm(probs, expand(top_ks).to(torch.int32))
    if apply_min_p:
        probs = _reference_min_p_renorm(probs, expand(min_ps))
    return probs.view(BS, DRAFT_TOKEN_NUM, -1)


def _sampling_info(
    *,
    temperatures=TEMPERATURES,
    top_ks=TOP_KS,
    top_ps=TOP_PS,
    min_ps=MIN_PS,
    is_all_greedy=False,
):
    """Mirrors the pool's gather: the need_* facts are derived from the
    per-request values, so a batch of defaults must trigger no filter
    (the surviving-slot recomputation that makes a mixed batch -- and a
    batch after filter_batch -- behave per request)."""
    facts = SamplingFacts(
        all_greedy=is_all_greedy,
        any_greedy=is_all_greedy,
        need_top_k=bool((top_ks != VOCAB).any()),
        need_top_p=bool((top_ps != 1.0).any()),
        need_min_p=bool((min_ps > 0).any()),
    )
    return SimpleNamespace(
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        sampling_seeds=None,
        facts=facts,
    )


def _close(actual, expected, atol=2e-4):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-4)


def _eagle_verify_input():
    return SimpleNamespace(
        draft_token=torch.arange(ROWS, dtype=torch.int64),
        draft_token_num=DRAFT_TOKEN_NUM,
        max_tree_depth=DRAFT_TOKEN_NUM,
        tree_topk=1,
        retrieve_index=torch.arange(ROWS, dtype=torch.int32),
        retrieve_next_token=torch.zeros(ROWS, dtype=torch.int32),
        retrieve_next_sibling=torch.zeros(ROWS, dtype=torch.int32),
        draft_probs=None,
    )


def _eagle_batch(sampling_info):
    return SimpleNamespace(
        device="cpu",
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.arange(BS, dtype=torch.int64),
        sampling_info=sampling_info,
    )


def _eagle_logits_output():
    return SimpleNamespace(
        next_token_logits=LOGITS.clone(),
        next_token_logits_vocab_shard=None,
    )


@contextlib.contextmanager
def _fake_eagle_kernels(captured):
    """Route the EAGLE verify through the CPU references and record what
    the tree kernel is handed. The verify's min_p stage stays the real
    ``min_p_renorm_prob`` -- it is the thing under test."""

    def _tree_sampling_target_only(**kwargs):
        captured["target_probs"] = kwargs["target_probs"]
        captured["draft_probs"] = kwargs["draft_probs"]

    spec = SimpleNamespace(
        speculative_use_rejection_sampling=False,
        speculative_use_block_verification=False,
        speculative_accept_threshold_single=1.0,
        speculative_accept_threshold_acc=1.0,
    )
    parallel = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=1),
        attn_tp_group=SimpleNamespace(world_size=1),
    )
    from sglang.srt import runtime_context
    from sglang.srt.layers import dp_attention

    with mock.patch.object(
        eagle_utils, "get_spec", lambda: spec
    ), mock.patch.object(
        eagle_utils, "_is_cpu", False
    ), mock.patch.object(
        eagle_utils, "_is_hip", False
    ), mock.patch.object(
        eagle_utils, "_is_xpu", False
    ), mock.patch.object(
        eagle_utils, "tree_speculative_sampling_target_only",
        _tree_sampling_target_only,
    ), mock.patch.object(
        eagle_utils, "chain_speculative_sampling_triton", mock.MagicMock()
    ), mock.patch.object(
        eagle_utils, "top_k_renorm_prob", _reference_top_k_renorm
    ), mock.patch.object(
        eagle_utils, "top_p_renorm_prob", _reference_top_p_renorm
    ), mock.patch.object(
        runtime_context, "get_parallel", lambda: parallel
    ), mock.patch.object(
        dp_attention, "is_dp_attention_enabled", lambda: False
    ):
        yield captured


def _run_eagle(sampling_info):
    with _fake_eagle_kernels({}) as captured:
        eagle_sample(
            verify_input=_eagle_verify_input(),
            batch=_eagle_batch(sampling_info),
            logits_output=_eagle_logits_output(),
            logits=LOGITS.clone(),
            sampling_info=sampling_info,
            watermark=False,
        )
    return captured


class TestSpecVerifyMinP(unittest.TestCase):
    def test_top_k_reference_selects_by_value_not_column_order(self):
        # The stand-ins above must not be a first-k shortcut, or every
        # expectation below would be self-fulfilling.
        probs = torch.tensor([[0.1, 0.4, 0.05, 0.2, 0.25]])
        _close(
            _reference_top_k_renorm(probs, torch.tensor([3])),
            torch.tensor([[0.0, 0.4706, 0.0, 0.2353, 0.2941]]),
        )

    def test_eagle_nonzero_min_p_filters_the_target_distribution(self):
        captured = _run_eagle(_sampling_info())
        target_probs = captured["target_probs"]
        self.assertEqual(target_probs.shape, (BS, DRAFT_TOKEN_NUM, VOCAB))
        _close(target_probs, _reference_target_probs())
        # Every row is still a distribution, because the one tensor feeds
        # both the acceptance test and the final/bonus draw.
        _close(
            target_probs.sum(dim=-1),
            torch.ones(
                BS,
                DRAFT_TOKEN_NUM,
            ),
        )
        # The bonus draw consumes the same filtered tensor: the kernel
        # receives the zeros placeholder whose shape is the filtered
        # target_probs, never a second unfiltered distribution.
        self.assertEqual(captured["draft_probs"].shape, target_probs.shape)
        self.assertEqual(float(captured["draft_probs"].abs().sum()), 0.0)

    def test_eagle_each_request_is_filtered_with_its_own_min_p(self):
        rows = _run_eagle(_sampling_info())["target_probs"].reshape(
            ROWS, VOCAB
        )
        # Base behavior: every one of these rows came out of the
        # top-k/top-p chain. Which columns survive is not the first k in
        # token order, and the two rows of a request are not
        # interchangeable.
        _close(rows[0], EXPECTED_OPEN_ROW)
        _close(rows[2], EXPECTED_CUT_ROW)
        _close(rows[1], EXPECTED_OPEN_ROW_2)
        _close(rows[3], EXPECTED_CUT_ROW_2)
        self.assertEqual(int((rows[0] > 0).sum()), 3, "min_p=0 keeps the top-p support")
        self.assertEqual(int((rows[2] > 0).sum()), 1, "min_p=0.5 keeps only the row maximum")
        _close(rows[2].sum(), torch.tensor(1.0))

    def test_eagle_min_p_is_the_only_difference_between_two_requests(self):
        # Same logits, same temperature, two draft rows each; the requests
        # differ only in min_p (0.0 vs 0.5). Without the per-request
        # filter they were the same row.
        rows = _run_eagle(_sampling_info(temperatures=torch.ones(BS, 1)))[
            "target_probs"
        ].reshape(ROWS, VOCAB)
        _close(rows[0], EXPECTED_OPEN_ROW)
        _close(rows[2], EXPECTED_CUT_ROW_SAME_TEMP)
        self.assertEqual(int((rows[0] > 0).sum()), 3)
        self.assertEqual(int((rows[2] > 0).sum()), 2)
        _close(rows[2].sum(), torch.tensor(1.0))

    def test_eagle_default_min_p_leaves_the_existing_distribution_untouched(self):
        zero_min_ps = torch.zeros(BS)
        rows = _run_eagle(_sampling_info(min_ps=zero_min_ps))["target_probs"].reshape(
            ROWS, VOCAB
        )
        _close(
            rows,
            _reference_target_probs(min_ps=zero_min_ps, apply_min_p=False).reshape(
                ROWS, VOCAB
            ),
        )
        # Rows where the filter would have bitten are untouched when the
        # request did not ask for it, at both temperatures.
        _close(rows[0], EXPECTED_OPEN_ROW)
        _close(rows[2], EXPECTED_OPEN_ROW_T07)
        _close(rows[3], EXPECTED_OPEN_ROW_2_T07)

    def test_eagle_greedy_requests_never_reach_the_min_p_filter(self):
        greedy = _sampling_info(min_ps=torch.ones(BS), is_all_greedy=True)
        greedy_fn = mock.MagicMock(
            side_effect=lambda **kwargs: (
                kwargs["predicts"],
                kwargs["accept_index"],
                kwargs["accept_token_num"],
            )
        )
        with _fake_eagle_kernels({}) as captured, mock.patch.object(
            eagle_utils, "verify_tree_greedy_func", greedy_fn
        ):
            eagle_sample(
                verify_input=_eagle_verify_input(),
                batch=_eagle_batch(greedy),
                logits_output=_eagle_logits_output(),
                logits=LOGITS.clone(),
                sampling_info=greedy,
                watermark=False,
            )
        self.assertTrue(greedy_fn.called)
        self.assertEqual(captured, {})  # the sampling kernel, and the filter, were not used

    def test_the_shared_min_p_stage_is_the_samplers_rule(self):
        # The verify stage is the sampler's own min_p_renorm_prob; the
        # stage mutates in place, so the checks below always pass fresh
        # copies.
        from sglang.srt.layers.sampling_renorm import min_p_renorm_prob

        probs = torch.tensor([[0.6, 0.2, 0.15, 0.05], [0.9, 0.05, 0.04, 0.01]])
        out = min_p_renorm_prob(probs.clone(), torch.tensor([0.4, 0.02]))
        _close(out[0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
        # 0.01 < 0.9 * 0.02, so the tail is cut and the rest is renormalized.
        _close(out[1], torch.tensor([0.9, 0.05, 0.04, 0.0]) / 0.99)
        # A row that loses nothing is returned unchanged (already a
        # distribution).
        _close(min_p_renorm_prob(probs.clone(), torch.zeros(2)), probs)
        # The cut is invariant to renormalizing first, which is why the
        # stage's position after top-k/top-p is not a correctness question.
        _close(
            min_p_renorm_prob(probs * 0.5, torch.tensor([0.4, 0.02])),
            min_p_renorm_prob(probs.clone(), torch.tensor([0.4, 0.02])),
        )


if __name__ == "__main__":
    unittest.main()
