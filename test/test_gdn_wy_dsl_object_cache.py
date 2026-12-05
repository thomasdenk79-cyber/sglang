"""CPU tests for the optional GDN WY plain CuTe DSL object cache."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def aot(monkeypatch, tmp_path):
    path = (
        Path(__file__).resolve().parents[1]
        / "flashinfer-overlays"
        / "vt"
        / "flashinfer"
        / "gdn_kernels"
        / "gdn_aot_cache.py"
    )
    spec = importlib.util.spec_from_file_location("gdn_wy_aot_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("SGLANG_GDN_AOT", "1")
    monkeypatch.setenv("CUTE_DSL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(module, "_environment_fingerprint", Mock(return_value="env"))
    monkeypatch.setattr(module, "_device_fingerprint", Mock(return_value=("sm120",)))
    return module


def _tensor(shape=(4, 8, 16), stride=(128, 16, 1), mark="dyn0"):
    return (
        "q",
        mark,
        SimpleNamespace(
            shape=shape,
            stride=lambda: stride,
            dtype="bf16",
            device=SimpleNamespace(type="cuda"),
        ),
    )


class Kernel:
    pass


def test_disabled_is_original_compile_path(aot, monkeypatch, tmp_path):
    monkeypatch.delenv("SGLANG_GDN_AOT")
    compiled = object()
    compile_fn = Mock(return_value=compiled)

    result = aot.compile_or_load_dsl_object(
        site="wy",
        kernel=Kernel(),
        cache_key=(4,),
        tensors=[_tensor()],
        scalars=(1.0,),
        options=None,
        compile_fn=compile_fn,
    )

    assert result is compiled
    compile_fn.assert_called_once_with()
    assert list(tmp_path.iterdir()) == []


def test_store_then_load_preserves_compiled_contract(aot, monkeypatch, tmp_path):
    compiled = Mock()
    compiled.dump_to_object.side_effect = lambda symbol: ("object:" + symbol).encode()
    loaded = Mock(name="loaded function")
    compile_fn = Mock(return_value=compiled)
    monkeypatch.setattr(
        aot,
        "_load_dsl_symbol",
        Mock(side_effect=lambda path, symbol: (object(), loaded)),
    )
    kwargs = dict(
        site="wy",
        kernel=Kernel(),
        cache_key=(4, 8),
        tensors=[_tensor()],
        scalars=(1.0, 8, 16),
        options=(SimpleNamespace(value="sm120"),),
        compile_fn=compile_fn,
    )

    assert aot.compile_or_load_dsl_object(**kwargs) is compiled
    (object_path,) = (tmp_path / "gdn_aot").iterdir()
    assert object_path.name.startswith("wy-") and object_path.suffix == ".o"
    symbol = "gdn_wy_" + object_path.stem.removeprefix("wy-")[:24]
    assert object_path.read_bytes() == ("object:" + symbol).encode()
    compile_fn.assert_called_once_with()

    assert aot.compile_or_load_dsl_object(**kwargs) is loaded
    compile_fn.assert_called_once_with()


def test_unstable_key_falls_back_without_export(aot, monkeypatch, tmp_path):
    unstable = object()
    compiled = object()
    export = Mock()
    monkeypatch.setattr(aot, "_store_dsl_object", export)

    assert aot.compile_or_load_dsl_object(
        site="wy",
        kernel=Kernel(),
        cache_key=(unstable,),
        tensors=[_tensor()],
        scalars=(),
        options=None,
        compile_fn=lambda: compiled,
    ) is compiled
    export.assert_not_called()
    assert list(tmp_path.iterdir()) == []
