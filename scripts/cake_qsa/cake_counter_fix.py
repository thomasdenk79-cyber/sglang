# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Stage the fused-merge counter fix into a standalone Cake QSA NVFP4 package.

FlashInfer v0.7.4, v0.7.5.post1, v0.7.6rc2 and the inspected main snapshot all
carry the byte-identical ``cake_backend.py`` (sha256 3f78c9c4...) and zeroes a
caller workspace's merge counters once per (storage, rows * kv_heads). The partials
of a call with fewer rows start inside a wider call's counter slot, so the wider call
later launches on stale counters and traps in the merge handshake. The fix zeroes the
call's counters in-stream before every fused launch (a fill node under capture).

SHA-guarded both ways: only the known upstream revision is patched, and the result
must equal the GPU-exercised fixed file. Used by ``build_cake_qsa_sm120.py``.
"""
import hashlib
from pathlib import Path

MODIFIED_FILES = ("cake_backend.py",)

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
