# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Focused CPU tests for the opt-in startup timing markers in ``sglang._front_timing``.

The module must stay import-closed (stdlib only) and byte-identical to REF
``0bacb363cf5:python/sglang/_front_timing.py``; these tests pin its observable
contract: flag-off silence, the line format, phase de-duplication, the
``child_pid`` escape hatch, the clamped clock, and the ``/proc/self/stat``
fallback.
"""

import io
import os
import time
import unittest
from unittest.mock import patch

from sglang import _front_timing as ft
from sglang._front_timing import front_phase
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

LINE_RE = r"^\[sglang-front\] pid=\d+ seconds=\d+\.\d{6} phase=[a-z0-9_]+( child_pid=\d+)?\n$"


class FrontTimingTest(unittest.TestCase):
    def setUp(self):
        self._start_time = ft._start_time
        self._import_time = ft._import_time
        self._seen = set(ft._seen)
        ft._start_time = None
        ft._seen.clear()

    def tearDown(self):
        ft._start_time = self._start_time
        ft._import_time = self._import_time
        ft._seen.clear()
        ft._seen.update(self._seen)

    def _emit(self, phase, **kwargs):
        """Run one marked phase with the flag forced on and stderr captured."""
        stream = io.StringIO()
        with patch.dict(os.environ, {"SGLANG_FRONT_TIMING": "1"}), patch(
            "sys.stderr", stream
        ):
            front_phase(phase, **kwargs)
        return stream.getvalue()

    def test_flag_off_writes_nothing(self):
        for env in ({}, {"SGLANG_FRONT_TIMING": "0"}, {"SGLANG_FRONT_TIMING": "true"}):
            stream = io.StringIO()
            with patch.dict(os.environ, env, clear=True), patch(
                "sys.stderr", stream
            ):
                self.assertIsNone(front_phase("quiet_phase"))
            self.assertEqual(stream.getvalue(), "")
        # Suppressed phases must not occupy the de-duplication set either.
        self.assertNotIn("quiet_phase", ft._seen)

    def test_flag_on_emits_exact_line_format(self):
        out = self._emit("first_import")
        self.assertRegex(out, LINE_RE)
        self.assertIn(f"pid={os.getpid()}", out)
        self.assertIn("phase=first_import\n", out)
        self.assertNotIn("child_pid=", out)
        self.assertIn("first_import", ft._seen)

    def test_seconds_measured_from_pinned_process_start(self):
        # Pin the process start to the module import time: the reported
        # seconds must cover the elapsed import-to-now span and stay sane.
        ft._start_time = ft._import_time
        out = self._emit("startup")
        seconds = float(out.split("seconds=")[1].split()[0])
        self.assertGreaterEqual(seconds, 0.0)
        self.assertLess(seconds, 3600.0)

    def test_seconds_clamped_non_negative(self):
        ft._start_time = float("inf")
        out = self._emit("late_phase")
        self.assertIn("seconds=0.000000", out)

    def test_duplicate_phase_suppressed(self):
        first = self._emit("registry_done")
        second = self._emit("registry_done")
        self.assertEqual(second, "")
        self.assertEqual(first.count("\n"), 1)

    def test_child_pid_marks_bypass_dedup_and_carry_pid(self):
        self._emit("worker_ready")
        child = self._emit("worker_ready", child_pid=4321)
        self.assertRegex(child, LINE_RE)
        self.assertIn(" child_pid=4321\n", child)
        # The child marker still marks the same phase.
        self.assertIn("phase=worker_ready child_pid=4321\n", child)
        # A repeated child mark is not swallowed by the parent-phase dedup.
        again = self._emit("worker_ready", child_pid=4322)
        self.assertRegex(again, LINE_RE)
        self.assertIn(" child_pid=4322\n", again)
        # Child marks do not pollute the de-duplication set.
        self.assertNotIn("worker_ready child_pid=4321", ft._seen)

    def test_process_start_uses_proc_stat_clock(self):
        start = ft._process_start()
        self.assertIsInstance(start, float)
        age = time.monotonic() - start
        # The test process just started; the boot-clock age must be plausible.
        self.assertGreaterEqual(age, -1.0)
        self.assertLess(age, 3600.0)

    def test_process_start_falls_back_to_import_time(self):
        with patch("builtins.open", side_effect=OSError):
            self.assertIs(ft._process_start(), ft._import_time)
        with patch.object(
            time, "clock_gettime", side_effect=AttributeError("no boottime")
        ):
            self.assertIs(ft._process_start(), ft._import_time)

    def test_import_is_stdlib_only(self):
        with open(ft.__file__, encoding="utf-8") as handle:
            src = handle.read()
        for line in src.splitlines():
            if line.startswith(("import ", "from ")):
                root = line.split()[1].split(".")[0]
                self.assertIn(
                    root,
                    {"os", "sys", "time", "_thread"},
                    f"_front_timing must stay import-closed, found: {line}",
                )


if __name__ == "__main__":
    unittest.main()
