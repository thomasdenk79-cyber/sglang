"""Wiring gate for weight readahead (SGLANG_WEIGHT_READAHEAD[_TOUCH]).

A05 warmed the page cache ahead of the mmap safetensors loop; U2 lost the
reader, so the launcher flags were set but never read. Readahead only warms
the page cache; the loop still reads through safe_open. The static part
runs without torch; the readahead worker itself needs only the stdlib.
"""

import collections
import ctypes
import itertools
import logging
import math
import mmap
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import List, Optional

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"
WEIGHT_UTILS = SRT / "model_loader" / "weight_utils.py"


class TestU2WeightReadaheadWiring(unittest.TestCase):
    def test_env_flags_declared(self):
        text = (SRT / "environ.py").read_text()
        self.assertRegex(text, r"SGLANG_WEIGHT_READAHEAD = EnvBool\(False\)")
        self.assertRegex(text, r"SGLANG_WEIGHT_READAHEAD_TOUCH = EnvBool\(False\)")
        self.assertIn("SGLANG_WEIGHT_READAHEAD_THREADS = ", text)
        self.assertIn("SGLANG_WEIGHT_READAHEAD_AHEAD_GB = ", text)

    def test_both_safetensors_iterators_start_and_stop(self):
        text = WEIGHT_UTILS.read_text()
        self.assertIn("if not envs.SGLANG_WEIGHT_READAHEAD.get():", text)
        self.assertIn("self._touch = envs.SGLANG_WEIGHT_READAHEAD_TOUCH.get()", text)
        for func in (
            "def safetensors_weights_iterator(",
            "def buffered_multi_thread_safetensors_weights_iterator(",
        ):
            body = text.split(func, 1)[1].split("\ndef ", 1)[0]
            self.assertIn("start_weight_readahead(hf_weights_files)", body)
            self.assertIn("if not prefetch and not disable_mmap", body)
            self.assertIn("readahead.advance(consumed)", body)
            self.assertIn("readahead.stop()", body)

    def test_readahead_reads_every_shard(self):
        class _Env:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        class envs:
            SGLANG_WEIGHT_READAHEAD = _Env(True)
            SGLANG_WEIGHT_READAHEAD_THREADS = _Env(2)
            SGLANG_WEIGHT_READAHEAD_AHEAD_GB = _Env(1.0)
            SGLANG_WEIGHT_READAHEAD_TOUCH = _Env(True)
            SGLANG_PREFETCH_BLOCK_SIZE_MB = _Env(1)

        text = WEIGHT_UTILS.read_text()
        start = text.index("class _WeightReadaheadMincore:")
        end = text.index("def _drop_file_cache_after_load(")
        namespace = dict(
            ctypes=ctypes, itertools=itertools, logger=logging.getLogger("ra-test"),
            math=math, mmap=mmap, os=os, threading=threading, time=time,
            collections=collections, envs=envs, List=List, Optional=Optional,
        )
        exec(compile(text[start:end], str(WEIGHT_UTILS), "exec"), namespace)
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for index in range(3):
                path = os.path.join(tmp, f"s{index}.bin")
                with open(path, "wb") as f:
                    f.write(os.urandom((1 << 20) + 4096 * index + 17))
                files.append(path)
            handle = namespace["start_weight_readahead"](files)
            # Workers exit once every shard is claimed and read.
            for thread in handle._threads:
                thread.join(timeout=10)
            handle.advance(len(files))
            handle.stop()
            self.assertEqual(handle.files_started, len(files))
            self.assertEqual(handle.errors, 0)
            self.assertEqual(
                handle.bytes_read + handle.bytes_cached,
                sum(os.path.getsize(path) for path in files),
            )


if __name__ == "__main__":
    unittest.main()
