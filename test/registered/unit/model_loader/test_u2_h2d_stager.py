# SPDX-License-Identifier: Apache-2.0

import torch

from sglang.srt.model_loader.h2d_stager import H2DStager


def test_stager_copies_cpu_tensor_through_staging_buffer():
    allocations = []
    copied = []

    def allocate(size):
        allocations.append(size)
        return torch.empty(size, dtype=torch.uint8)

    stager = H2DStager(
        slot_bytes=512,
        num_slots=1,
        allocate=allocate,
        device_copy=lambda dst, staged: copied.append((dst, staged.clone())),
    )
    src = torch.tensor([1.0, 2.0, 3.0])
    dst = torch.empty_like(src)

    assert stager.copy(dst, src)
    assert allocations == [512]
    assert torch.equal(copied[0][1], src)
