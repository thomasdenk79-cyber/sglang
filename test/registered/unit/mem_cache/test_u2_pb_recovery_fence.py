"""CPU invariants for the Mamba physical-slot recovery fence (pb_recovery_fence)."""

import unittest
from types import SimpleNamespace

from sglang.srt.mem_cache import pb_recovery_fence
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _WeakrefableBackend:
    pass


class _FakeEvent:
    """Minimal torch.cuda.Event stand-in: no CUDA, explicit state control."""

    def __init__(self, ready=False):
        self.ready = ready
        self.waits = 0
        self.syncs = 0

    def query(self):
        return self.ready

    def wait(self):
        self.waits += 1

    def synchronize(self):
        self.syncs += 1


class TestPbRecoveryFence(CustomTestCase):
    def test_register_keeps_pending_and_drops_finished_dead_owner(self):
        pool = SimpleNamespace()
        backend_a = _WeakrefableBackend()
        done_dead = _FakeEvent(ready=True)
        pb_recovery_fence.register_recovery_event(pool, backend_a, done_dead)
        # Dead owner + finished event: the next registration must prune it.
        del backend_a
        pending = _FakeEvent(ready=False)
        backend_b = _WeakrefableBackend()
        pb_recovery_fence.register_recovery_event(pool, backend_b, pending)

        entries = pool._pb_recovery_events
        self.assertEqual(len(entries), 1)
        owner, event = entries[0]
        self.assertIs(owner(), backend_b)
        self.assertIs(event, pending)

    def test_wait_fences_pending_event_once_and_skips_ready(self):
        pool = SimpleNamespace()
        backend = _WeakrefableBackend()
        pending = _FakeEvent(ready=False)
        ready = _FakeEvent(ready=True)
        pb_recovery_fence.register_recovery_event(pool, backend, pending)
        pb_recovery_fence.register_recovery_event(pool, backend, ready)

        pb_recovery_fence.wait_for_pending_commit(pool)
        self.assertEqual(pending.waits, 1)
        self.assertEqual(ready.waits, 0)
        self.assertEqual(pending.syncs, 0)

        # A pending event is never dropped: a second fence waits again.
        pb_recovery_fence.wait_for_pending_commit(pool)
        self.assertEqual(pending.waits, 2)

    def test_host_fence_synchronizes_instead_of_stream_wait(self):
        pool = SimpleNamespace()
        backend = _WeakrefableBackend()
        pending = _FakeEvent(ready=False)
        pb_recovery_fence.register_recovery_event(pool, backend, pending)

        pb_recovery_fence.wait_for_pending_commit(pool, host=True)
        self.assertEqual(pending.syncs, 1)
        self.assertEqual(pending.waits, 0)

    def test_empty_pool_fence_is_noop(self):
        pool = SimpleNamespace()
        pb_recovery_fence.wait_for_pending_commit(pool)
        pb_recovery_fence.wait_for_pending_commit(pool, host=True)
        self.assertEqual(getattr(pool, "_pb_recovery_events", ()), ())


if __name__ == "__main__":
    unittest.main()
