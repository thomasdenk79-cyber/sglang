"""Wiring gate for O_DIRECT weight reads (SGLANG_WEIGHT_DIRECT_READ).

A05 read mmap safetensors shards through O_DIRECT spans; U2 lost the reader,
so the launcher flag was set but never read. The static part runs without
torch. With torch + safetensors installed, the reader's tensors are compared
byte for byte with safe_open (the stock path).
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"
WEIGHT_UTILS = SRT / "model_loader" / "weight_utils.py"
HAVE_TORCH = all(
    importlib.util.find_spec(name) is not None for name in ("torch", "safetensors")
)


class TestU2WeightDirectReadWiring(unittest.TestCase):
    def test_env_flags_declared(self):
        text = (SRT / "environ.py").read_text()
        self.assertRegex(text, r"SGLANG_WEIGHT_DIRECT_READ = EnvBool\(False\)")
        for name in ("THREADS", "SPAN_MB", "AHEAD_GB", "BLOCK_MB"):
            self.assertIn(f"SGLANG_WEIGHT_DIRECT_READ_{name} = ", text)

    def test_both_safetensors_iterators_dispatch(self):
        text = WEIGHT_UTILS.read_text()
        for func in (
            "def safetensors_weights_iterator(",
            "def buffered_multi_thread_safetensors_weights_iterator(",
        ):
            body = text.split(func, 1)[1].split("\ndef ", 1)[0]
            self.assertIn(
                "if not disable_mmap and not prefetch and "
                "envs.SGLANG_WEIGHT_DIRECT_READ.get():",
                body,
            )
            self.assertIn("yield from _direct_read_safetensors_weights(", body)

    @unittest.skipUnless(HAVE_TORCH, "torch/safetensors not installed")
    def test_direct_read_matches_safe_open(self):
        import collections
        import itertools
        import json
        import logging
        import math
        import mmap
        import struct
        import sys
        import threading
        import time
        from dataclasses import dataclass
        from typing import List, Optional

        import safetensors
        import safetensors.torch
        import torch
        from torch.multiprocessing.reductions import StorageWeakRef

        class _Env:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        class envs:
            SGLANG_WEIGHT_DIRECT_READ_THREADS = _Env(2)
            # Small spans force multiple spans per shard and buffer reuse.
            SGLANG_WEIGHT_DIRECT_READ_SPAN_MB = _Env(1)
            SGLANG_WEIGHT_DIRECT_READ_AHEAD_GB = _Env(0.004)
            SGLANG_WEIGHT_DIRECT_READ_BLOCK_MB = _Env(1)

        def tqdm(items, **_):
            class _Bar(list):
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            return _Bar(items)

        tqdm._get_free_pos = lambda: 0
        text = WEIGHT_UTILS.read_text()
        start = text.index("_DIRECT_READ_ALIGNMENT = ")
        end = text.index("def safetensors_weights_iterator(")
        namespace = dict(
            collections=collections, itertools=itertools, json=json,
            logger=logging.getLogger("direct-read-test"), math=math, mmap=mmap,
            os=os, struct=struct, sys=sys, threading=threading, time=time,
            dataclass=dataclass, List=List, Optional=Optional,
            safetensors=safetensors, torch=torch, StorageWeakRef=StorageWeakRef,
            envs=envs, tqdm=tqdm, BAR_FORMAT=None,
            _drop_file_cache_after_load=lambda path: None,
        )
        exec(compile(text[start:end], str(WEIGHT_UTILS), "exec"), namespace)
        reader = namespace["_direct_read_safetensors_weights"]

        torch.manual_seed(0)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            files = []
            for shard in range(3):
                tensors = {
                    f"s{shard}.w{i}": torch.randn(64 + i * 37, 129 + shard)
                    .to(dtype)
                    .contiguous()
                    for i, dtype in enumerate(
                        (torch.float32, torch.bfloat16, torch.float16, torch.int8)
                        * 3
                    )
                }
                tensors[f"s{shard}.odd"] = torch.arange(7, dtype=torch.uint8)
                tensors[f"s{shard}.empty"] = torch.empty(0, 5)
                path = os.path.join(tmp, f"m{shard}.safetensors")
                safetensors.torch.save_file(tensors, path)
                files.append(path)

            stock = []
            for path in files:
                with safetensors.safe_open(path, framework="pt", device="cpu") as f:
                    stock.extend((name, f.get_tensor(name)) for name in f.keys())
            direct = [
                (name, tensor.clone()) for name, tensor in reader(
                    files, None, None, False, False
                )
            ]
        self.assertEqual([n for n, _ in stock], [n for n, _ in direct])
        for (name, a), (_, b) in zip(stock, direct):
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape), name)
            self.assertTrue(
                torch.equal(a.view(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
                if a.numel()
                else b.numel() == 0,
                name,
            )


if __name__ == "__main__":
    unittest.main()
