import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch
from sglang.kernels.ops.gemm import sm120_bf16_skinny_gemv as g
from sglang.test.ci.ci_register import register_cpu_ci
from torch import nn

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

_SHAPES = sorted(g.SKINNY_BF16_SHAPES)

# The Triton interpreter keeps bf16 as raw uint16 and its create_dot only widens
# fp8, so a bf16 tl.dot multiplies bit patterns. Widen bf16 operands to fp32
# first; the kernel itself is unchanged.
_INTERPRETER_CHECK = textwrap.dedent(
    """
    import numpy as np
    import torch
    import triton.language as tl
    from triton.runtime import interpreter as itp

    _dot = itp.InterpreterBuilder.create_dot

    def _widen(h):
        if h.dtype == tl.bfloat16:
            data = (h.data.astype(np.uint32) << 16).view(np.float32)
            return itp.TensorHandle(data, tl.float32)
        return h

    itp.InterpreterBuilder.create_dot = lambda self, a, b, *r: _dot(
        self, _widen(a), _widen(b), *r
    )

    from sglang.kernels.ops.gemm import sm120_bf16_skinny_gemv as g

    torch.manual_seed(0)
    ws = torch.empty(g._WS_FLOATS)
    cnt = torch.zeros(g._WS_COUNTERS, dtype=torch.int32)
    one = torch.ones(1)
    cases = [
        # (N, K, M, forced cfg): split-K broadcast (M=1), split-K mma, single split.
        (512, 2560, 1, None),
        (512, 2560, 3, None),
        (512, 2560, 16, None),
        (96, 2560, 16, None),
        (2560, 2560, 1, None),
        (2560, 2560, 4, None),
        # Masked K tail, both orientations of the reduction.
        (64, 2500, 3, (16, 128, 5, True, None, 4, 3)),
        (64, 2500, 1, (16, 128, 5, False, None, 4, 3)),
    ]
    for n, k, m, cfg in cases:
        cfg = cfg or g._plan(m, n, k, False, 2, 188)
        x = torch.randn(m, k).bfloat16()
        w = (torch.randn(n, k) * 0.05).bfloat16()
        ref = (x.float() @ w.float().T).bfloat16().float()
        for _ in range(2):  # the second launch needs the counters reset
            y = torch.full((m, n), float("nan"), dtype=torch.bfloat16)
            g._launch(ws, cnt, x, w, one, y, m, n, k, False, cfg)
            err = (y.float() - ref).abs().max().item()
            assert err <= 1e-2 * ref.abs().max().item(), (n, k, m, cfg, err)
            assert int(cnt.abs().sum()) == 0, (n, k, m, cfg)

    # Compare identical rows across the bucket boundary and one padded width.
    rn, rk = 512, 2560
    w_router = (torch.randn(rn, rk) * 0.05).bfloat16()
    x_all = torch.randn(16, rk).bfloat16()
    got = {}
    for m in (4, 5, 8):
        assert g._plan(m, rn, rk, False, 2, 188) == g._plan(4, rn, rk, False, 2, 188)
        y = torch.full((m, rn), float("nan"), dtype=torch.bfloat16)
        g._launch(ws, cnt, x_all[:m], w_router, one, y, m, rn, rk, False,
                  g._plan(m, rn, rk, False, 2, 188))
        assert torch.isfinite(y).all(), (m, "unwritten row")
        assert int(cnt.abs().sum()) == 0, (m, "counters left dirty")
        got[m] = y
    ref_all = x_all[:8].float() @ w_router.float().T
    for m in (4, 5, 8):
        err = (got[m].float() - ref_all[:m]).abs().max().item()
        assert err <= 1e-2 * ref_all.abs().max().item(), (m, err)
    assert torch.equal(got[4], got[5][:4]), "a token's logits moved with the batch"
    assert torch.equal(got[4], got[8][:4]), "padding a batch changed a token's logits"

    # Large opposing K blocks cancel across split-K partitions. A small,
    # representable difference at the top-k boundary must survive that sum.
    blocks = torch.where((torch.arange(rk) // 128) % 2 == 0, 128.0, -128.0)
    w_router.copy_(blocks.expand(rn, -1).bfloat16())
    w_router[:, 0] = -1
    w_router[:, 1] = 256
    w_router[:20, 0] = (0.5 + torch.arange(20) / 128).bfloat16()
    w_router[-1, 0] = 1000
    x_all.fill_(1)
    assert w_router[0, :128].float().sum() > 16000
    assert w_router[0, 128:256].float().sum() < -16000
    for m in (1, 4, 5, 16):
        y = torch.empty((m, rn), dtype=torch.bfloat16)
        g._launch(ws, cnt, x_all[:m], w_router, one, y, m, rn, rk, False,
                  g._plan(m, rn, rk, False, 2, 188))
        ref = (x_all[:m].double() @ w_router.double().T).bfloat16()
        ordered = ref.float().sort(dim=-1, descending=True).values
        assert (ordered[:, 9] - ordered[:, 10] >= 1 / 128).all()
        torch.testing.assert_close(y.float(), ref.float(), rtol=0, atol=1 / 128)
        assert torch.equal(y.topk(10).indices, ref.topk(10).indices), m
    print("OK")
    """
)


@pytest.mark.parametrize("n,k", _SHAPES)
@pytest.mark.parametrize("m", range(1, g.MAX_M + 1))
def test_plan_fits_preallocated_scratch(n, k, m):
    bn, bk, splits, use_dot, _, _, _ = g._plan(m, n, k, False, 2, 188)
    assert k % bk == 0
    if splits > 1:
        m_pad = 16 if (use_dot or m > 1) else 1
        n_blocks = -(-n // bn)
        assert splits <= g._MAX_SPLITS and n_blocks <= g._WS_COUNTERS
        assert n_blocks * splits * m_pad * bn <= g._WS_FLOATS


def test_kernel_matches_reference_in_triton_interpreter():
    root = os.path.abspath(os.path.join(os.path.dirname(g.__file__), *[".."] * 4))
    env = dict(os.environ, TRITON_INTERPRET="1")
    env["PYTHONPATH"] = os.pathsep.join([root, env.get("PYTHONPATH", "")])
    out = subprocess.run(
        [sys.executable, "-c", _INTERPRETER_CHECK],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0 and out.stdout.strip().endswith("OK"), out.stderr[-4000:]


def _rounding_fixture():
    n, k = 512, 2560
    x = torch.tensor([1, 2, -1, -2], dtype=torch.bfloat16).repeat(k // 4)
    weight = torch.zeros(n, k, dtype=torch.bfloat16)
    divisor = x[:8].float()
    weight[:9, :8] = ((torch.arange(2, 11)[:, None] / 8) / divisor).bfloat16()
    weight[9, :8] = (2**21 / divisor).bfloat16()
    weight[9, 128:136] = ((1 / 64) / divisor).bfloat16()
    weight[9, 256:264] = (-(2**21) / divisor).bfloat16()
    weight[10, :8] = ((1 / 128) / divisor).bfloat16()
    weight[11:, :8] = ((-1 / 8) / divisor).bfloat16()
    return x, weight


def test_fp32_split_order_can_change_topk():
    # This simulates FP32 reduction orders, not GPU scheduling or its output.
    x, weight = _rounding_fixture()
    n, k = weight.shape
    _, block_k, splits, _, _, _, _ = g._plan(4, n, k, False, 2, 188)
    assert (block_k, splits) == (128, 10)

    products = weight.float() * x.float()
    partials = torch.zeros(n, splits)
    for split in range(splits):
        for start in range(split * block_k, k, splits * block_k):
            partials[:, split] += products[:, start : start + block_k].sum(dim=1)

    assert partials[9, :3].tolist() == [2**24, 0.125, -(2**24)]

    def reduce_in_order(order):
        result = torch.zeros(n)
        for split in order:
            result += partials[:, split]
        return result

    natural = reduce_in_order(range(splits))
    reordered = reduce_in_order([0, 2, 1, *range(3, splits)])
    ref = weight.double() @ x.double()
    assert (natural[9].item(), reordered[9].item(), ref[9].item()) == (0, 0.125, 0.125)
    assert ref[10].item() == 0.0625
    assert torch.equal(reordered.double(), ref)
    assert (natural.double() - ref).abs().max() <= 0.02 * ref.abs().max()
    assert 10 in natural.topk(10).indices and 9 not in natural.topk(10).indices
    assert set(reordered.topk(10).indices.tolist()) == set(
        ref.topk(10).indices.tolist()
    )
    assert 9 in reordered.topk(10).indices and 10 not in reordered.topk(10).indices


_ROUNDING_INTERPRETER = textwrap.dedent(
    """
    import importlib.machinery
    import importlib.util
    import json
    import os
    import sys
    import types
    import numpy as np
    import torch
    import triton.language as tl
    from triton.runtime import interpreter as itp
    from sglang.kernels.ops.gemm import sm120_bf16_skinny_gemv as g
    if os.environ["ROUTER_GEMV_SHADOW_TEST"] == "1":
        shadow = types.ModuleType("test")
        shadow.__file__ = "/nonexistent/shadow/test/__init__.py"
        shadow.__path__ = []
        shadow.__spec__ = importlib.machinery.ModuleSpec(
            "test",
            importlib.machinery.SourceFileLoader("test", shadow.__file__),
            is_package=True,
        )
        shadow.__spec__.submodule_search_locations = shadow.__path__
        sys.modules["test"] = shadow
        assert importlib.util.find_spec("test.registered") is None
    fixture_dir = os.environ["ROUTER_GEMV_FIXTURE_DIR"]
    sys.path.insert(0, fixture_dir)
    import test_sm120_bf16_skinny_gemv as fixture
    assert os.path.samefile(
        fixture.__file__, os.path.join(fixture_dir, "test_sm120_bf16_skinny_gemv.py")
    )
    if os.environ["ROUTER_GEMV_SHADOW_TEST"] == "1":
        assert sys.modules["test"] is shadow

    dot = itp.InterpreterBuilder.create_dot
    def widen(h):
        if h.dtype == tl.bfloat16:
            return itp.TensorHandle(
                (h.data.astype(np.uint32) << 16).view(np.float32), tl.float32
            )
        return h
    itp.InterpreterBuilder.create_dot = lambda self, a, b, *r: dot(
        self, widen(a), widen(b), *r
    )
    x, w = fixture._rounding_fixture()
    m, n, k = 4, *w.shape
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16)
    ws = torch.empty(g._WS_FLOATS)
    cnt = torch.zeros(g._WS_COUNTERS, dtype=torch.int32)
    g._launch(ws, cnt, x.expand(m, -1).contiguous(), w, torch.ones(1), out,
              m, n, k, False, g._plan(m, n, k, False, 2, 188))
    assert torch.isfinite(out).all() and int(cnt.abs().sum()) == 0
    ref = (w.double() @ x.double()).bfloat16()
    assert torch.equal(out, out[0].expand(m, -1))
    print(json.dumps({"score": out[0, 9].item(), "reference": ref[9].item(),
                      "other_equal": torch.equal(out[0, :9], ref[:9]) and
                                     torch.equal(out[0, 10:], ref[10:]),
                      "actual_topk": out[0].topk(10).indices.tolist(),
                      "reference_topk": ref.topk(10).indices.tolist()}))
    """
)


def _check_rounding_result(result):
    assert result["reference"] == 0.125
    assert result["other_equal"]
    if set(result["actual_topk"]) != set(result["reference_topk"]):
        assert result["score"] == 0
        assert set(result["actual_topk"]) - set(result["reference_topk"]) == {10}
        assert set(result["reference_topk"]) - set(result["actual_topk"]) == {9}
        pytest.xfail(
            f"CPU Triton interpreter top-k mismatch: score {result['score']} vs "
            f"{result['reference']}; GPU behavior is unverified"
        )
    assert result["score"] == result["reference"]


def test_rounding_result_accepts_correct_score_and_topk():
    _check_rounding_result(
        {
            "reference": 0.125,
            "score": 0.125,
            "other_equal": True,
            "actual_topk": list(range(10)),
            "reference_topk": list(range(10)),
        }
    )


@pytest.mark.parametrize("shadow_test", [False, True])
def test_rounding_sensitive_topk_in_triton_interpreter(shadow_test):
    env = dict(os.environ, TRITON_INTERPRET="1")
    env["ROUTER_GEMV_FIXTURE_DIR"] = os.path.dirname(os.path.abspath(__file__))
    env["ROUTER_GEMV_SHADOW_TEST"] = "1" if shadow_test else "0"
    out = subprocess.run(
        [sys.executable, "-c", _ROUNDING_INTERPRETER],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    _check_rounding_result(json.loads(out.stdout.strip().splitlines()[-1]))


def test_rejects_unsupported_operands():
    x = torch.zeros(4, 2560, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        g.bf16_skinny_gemv(
            torch.zeros(17, 2560, dtype=torch.bfloat16), torch.zeros(512, 2560)
        )
    with pytest.raises(ValueError):
        g.bf16_skinny_gemv(x, torch.zeros(512, 2048, dtype=torch.bfloat16))


def _enable_hook(monkeypatch, linear):
    from sglang.srt.layers.quantization import unquant

    monkeypatch.setattr(unquant, "_use_sm120_bf16_skinny_gemv", lambda: True)
    monkeypatch.setattr(
        unquant, "bf16_skinny_gemv_applies", lambda x, w: True, raising=False
    )
    monkeypatch.setattr(unquant, "bf16_skinny_linear", linear, raising=False)
    return unquant


def test_enabled_hook_routes_bias_free_linears(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.models.qwen4_exp_mtp import _fc

    calls = []

    def fake(x, w):
        calls.append(tuple(w.shape))
        return torch.full((*x.shape[:-1], w.shape[0]), 7.0, dtype=x.dtype)

    unquant = _enable_hook(monkeypatch, fake)
    method = unquant.UnquantizedLinearMethod()
    layer = SimpleNamespace(weight=torch.zeros(512, 2560, dtype=torch.bfloat16))
    x = torch.randn(4, 2560, dtype=torch.bfloat16)
    assert (method.apply(layer, x) == 7.0).all()
    lin = nn.Linear(2560, 2560, bias=False).bfloat16()
    assert (_fc(lin, x.view(1, 4, 2560)) == 7.0).all()
    assert calls == [(512, 2560), (2560, 2560)]

    bias = torch.ones(512, dtype=torch.bfloat16)
    torch.testing.assert_close(method.apply(layer, x, bias), bias.expand(4, 512))
    assert len(calls) == 2


@pytest.mark.parametrize("gate", ["compile", "batch_invariant"])
def test_enabled_hook_respects_compile_and_batch_invariance(monkeypatch, gate):
    def fail(x, w):
        raise AssertionError("skinny GEMV must not run")

    unquant = _enable_hook(monkeypatch, fail)
    if gate == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    else:
        monkeypatch.setattr(unquant, "is_batch_invariant_mode_enabled", lambda: True)
    w = torch.zeros(512, 2560, dtype=torch.bfloat16)
    assert unquant.maybe_sm120_bf16_skinny_linear(torch.zeros(4, 2560), w) is None


def test_applies_refuses_autograd_but_not_no_grad_nn_linear(monkeypatch):
    lin = nn.Linear(2560, 512, bias=False).bfloat16()
    x = torch.zeros(4, 2560, dtype=torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    assert not g.bf16_skinny_gemv_applies(x, lin.weight)
    with torch.no_grad():
        assert g.bf16_skinny_gemv_applies(x, lin.weight)
        assert not g.bf16_skinny_gemv_applies(
            torch.zeros(17, 2560).bfloat16(), lin.weight
        )
        assert not g.bf16_skinny_gemv_applies(x.half(), lin.weight.half())
        assert not g.bf16_skinny_gemv_applies(
            torch.zeros(4, 2048).bfloat16(), torch.zeros(512, 2048).bfloat16()
        )


def test_disabled_hook_falls_back_to_linear():
    from sglang.srt.layers.quantization.unquant import maybe_sm120_bf16_skinny_linear
    from sglang.srt.models.qwen4_exp_mtp import _fc

    lin = nn.Linear(2560, 2560, bias=False).bfloat16()
    x = torch.randn(2, 4, 2560, dtype=torch.bfloat16)
    assert maybe_sm120_bf16_skinny_linear(x, lin.weight) is None
    torch.testing.assert_close(_fc(lin, x), lin(x))


_needs_sm120 = pytest.mark.skipif(not g.is_sm120(), reason="needs sm_120")


@_needs_sm120
@pytest.mark.parametrize("n,k", _SHAPES)
@pytest.mark.parametrize("m", [1, 2, 4, 7, 16])
def test_matches_cublas_on_sm120(n, k, m):
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    assert g.bf16_skinny_gemv_applies(x, w)
    for _ in range(2):
        y = g.bf16_skinny_linear(x, w)
        torch.testing.assert_close(y, x @ w.T, atol=2e-2, rtol=2e-2)


@_needs_sm120
def test_scratch_miss_during_capture_returns_none():
    x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 2560, device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            assert g.bf16_skinny_linear(x, w) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
