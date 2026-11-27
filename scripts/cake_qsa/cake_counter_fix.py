"""Proposed helper for scripts/cake_qsa/build_cake_qsa_sm120.py (not applied to any repo)."""
import hashlib
from pathlib import Path

CAKE_BACKEND_V074_SHA256 = "3f78c9c4e1f947bcd6280b404636c6b7cf7837f1cc0194b8d0dadf8718db855f"
CAKE_BACKEND_FIXED_SHA256 = "bdfc12998c507b080e5e2d0e0641dbe7033e32fe7af31fb1d7884fcf1c469956"
_ANCHOR = (
    "            arguments[_SLOT_COUNTERS],\n"
    "        ) = views\n"
    "        _launch(launches, arguments, device_index, stream)\n"
)
_FIXED = (
    "            arguments[_SLOT_COUNTERS],\n"
    "        ) = views\n"
    "        if fused:\n"
    "            # The partials of a call with fewer rows start inside this call's counter slot (the\n"
    "            # partials follow the counters at a row-dependent offset), and the merge handshake needs\n"
    "            # every counter's low 31 bits at zero, so the counters are zeroed in-stream on every\n"
    "            # fused call (recorded as a fill node under capture).\n"
    "            arguments[_SLOT_COUNTERS].zero_()\n"
    "        _launch(launches, arguments, device_index, stream)\n"
)


def apply_counter_fix(pkg: Path) -> str:
    path = pkg / "cake_backend.py"
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got == CAKE_BACKEND_FIXED_SHA256:
        return "already-fixed"
    if got != CAKE_BACKEND_V074_SHA256:
        raise SystemExit(f"cake_backend.py sha256 {got} is neither v0.7.4 nor the fixed copy")
    text = data.decode()
    if text.count(_ANCHOR) != 1:
        raise SystemExit("counter-fix anchor not found exactly once")
    out = text.replace(_ANCHOR, _FIXED).encode()
    if hashlib.sha256(out).hexdigest() != CAKE_BACKEND_FIXED_SHA256:
        raise SystemExit("patched cake_backend.py does not match the GPU-proven fixed copy")
    path.write_bytes(out)
    return "patched"
