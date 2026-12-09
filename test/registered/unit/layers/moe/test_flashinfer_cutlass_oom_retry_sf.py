"""CPU oracle unit tests for U2-P22b CUTLASS MoE OOM-retry scale splitting."""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
    _call_cutlass_moe_with_oom_retry,
)


def _sf_offset_128x4(row: int, col: int, num_k_tiles: int) -> int:
    """Exact C++ oracle: get_sf_out_offset_128x4 (fused_dit_layernorm.cuh)."""
    return (
        (row // 128) * (num_k_tiles * 512)
        + (col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (col % 4)
    )


def _swizzle_128x4_oracle(linear_sf: torch.Tensor, *, as_1d: bool = False) -> torch.Tensor:
    rows, sf_cols = linear_sf.shape
    num_m_tiles = (rows + 127) // 128
    num_k_tiles = (sf_cols + 3) // 4
    padded_rows = num_m_tiles * 128
    padded_k = num_k_tiles * 4
    flat = torch.zeros(padded_rows * padded_k, dtype=linear_sf.dtype)
    for r in range(rows):
        for c in range(sf_cols):
            flat[_sf_offset_128x4(r, c, num_k_tiles)] = linear_sf[r, c]
    return flat if as_1d else flat.view(padded_rows, padded_k)


def _unswizzle_128x4_oracle(
    swizzled_sf: torch.Tensor, rows: int, sf_cols: int
) -> torch.Tensor:
    num_k_tiles = (sf_cols + 3) // 4
    flat = swizzled_sf.contiguous().view(-1)
    out = torch.empty((rows, sf_cols), dtype=swizzled_sf.dtype)
    for r in range(rows):
        for c in range(sf_cols):
            out[r, c] = flat[_sf_offset_128x4(r, c, num_k_tiles)]
    return out


class TestCutlassMoeOomRetryScaleSplit(unittest.TestCase):
    def _run_oom_split(
        self,
        *,
        rows: int,
        sf_cols: int,
        max_chunk_rows: int,
        swizzled_input_sf: bool,
        as_1d: bool = False,
        corrupt_tail_value: int = 0,
    ):
        # Unique non-zero uint8 scale per (row, col) so any mis-indexing fails.
        linear_sf = (
            ((torch.arange(rows).unsqueeze(1) * 17 + torch.arange(sf_cols) * 5) % 251) + 1
        ).to(torch.uint8)
        if swizzled_input_sf:
            input_sf = _swizzle_128x4_oracle(linear_sf, as_1d=as_1d)
            if corrupt_tail_value:
                # Write sentinel into unused tail rows >= rows to verify tail rows
                # never leak into active chunk results.
                num_k_tiles = (sf_cols + 3) // 4
                padded_rows = ((rows + 127) // 128) * 128
                flat = input_sf.view(-1)
                for r in range(rows, padded_rows):
                    for c in range(sf_cols):
                        flat[_sf_offset_128x4(r, c, num_k_tiles)] = corrupt_tail_value
        else:
            input_sf = linear_sf.reshape(-1).clone() if as_1d else linear_sf.clone()

        x = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
        out = torch.zeros(rows, sf_cols, dtype=torch.float32)
        seen_chunk_rows = []
        seen_sf_ptrs = []

        def fake_cutlass(**kw):
            r = kw["input"].shape[0]
            if r > max_chunk_rows:
                raise MemoryError("CUDA out of memory")
            seen_chunk_rows.append(r)
            sf = kw["input_sf"]
            seen_sf_ptrs.append(sf.data_ptr())
            self.assertEqual(sf.ndim, 1 if as_1d else 2)
            if kw.get("swizzled_input_sf", True):
                decoded = _unswizzle_128x4_oracle(sf, r, sf_cols)
            else:
                decoded = sf.view(r, sf_cols)
            # Combine input token id and decoded scales into output.
            kw["output"].copy_(decoded.to(torch.float32) + kw["input"][:, :1] * 1000.0)
            return [kw["output"]]

        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.empty_cache"),
        ):
            res = _call_cutlass_moe_with_oom_retry(
                fake_cutlass,
                input=x,
                output=out,
                input_sf=input_sf,
                swizzled_input_sf=swizzled_input_sf,
                token_selected_experts=torch.zeros(rows, 2, dtype=torch.int32),
                token_final_scales=torch.ones(rows, 2, dtype=torch.float32),
            )

        self.assertIs(res[0], out)
        expected = linear_sf.to(torch.float32) + x[:, :1] * 1000.0
        torch.testing.assert_close(out, expected)
        self.assertEqual(sum(seen_chunk_rows), rows)
        return seen_chunk_rows, seen_sf_ptrs

    def test_linear_1d_2d_and_square(self):
        # Square (rows == sf_cols) previously triggered the buggy shape[-1] == rows branch.
        for rows, sf_cols in ((4, 4), (7, 5), (16, 16), (9, 10)):
            for as_1d in (False, True):
                with self.subTest(rows=rows, sf_cols=sf_cols, as_1d=as_1d):
                    self._run_oom_split(
                        rows=rows,
                        sf_cols=sf_cols,
                        max_chunk_rows=3,
                        swizzled_input_sf=False,
                        as_1d=as_1d,
                    )

    def test_swizzled_128x4_sub_tile_and_multi_tile(self):
        cases = [
            # Sub-tile (rows <= 128): odd, even, boundary, recursive split
            (2, 5, 1),
            (3, 7, 2),
            (7, 10, 2),
            (127, 5, 64),
            (128, 8, 32),
            # Multi-tile (rows > 128): M-tile boundary split + recursive sub-tile split
            (129, 5, 128),
            (130, 7, 64),
            (255, 8, 128),
            (256, 10, 128),
            (257, 5, 128),
            (300, 7, 64),
        ]
        for rows, sf_cols, max_chunk in cases:
            for as_1d in (False, True):
                with self.subTest(rows=rows, sf_cols=sf_cols, max_chunk=max_chunk, as_1d=as_1d):
                    self._run_oom_split(
                        rows=rows,
                        sf_cols=sf_cols,
                        max_chunk_rows=max_chunk,
                        swizzled_input_sf=True,
                        as_1d=as_1d,
                        corrupt_tail_value=255,
                    )

    def test_swizzled_multi_tile_splits_on_128_boundary(self):
        chunks, _ = self._run_oom_split(
            rows=300,
            sf_cols=8,
            max_chunk_rows=200,
            swizzled_input_sf=True,
        )
        # num_m_tiles=3 -> split_tiles=1 -> 128 + 172
        self.assertEqual(chunks, [128, 172])

    def test_default_swizzled_input_sf_bool_not_treated_as_tensor(self):
        # Verify default swizzled_input_sf (omitted from kwargs -> True) works.
        rows, sf_cols = 5, 8
        linear_sf = torch.arange(1, rows * sf_cols + 1, dtype=torch.uint8).view(rows, sf_cols)
        swz = _swizzle_128x4_oracle(linear_sf, as_1d=False)
        x = torch.zeros(rows, 2)
        out = torch.zeros(rows, sf_cols)

        def call(**kw):
            if kw["input"].shape[0] > 3:
                raise MemoryError("CUDA out of memory")
            decoded = _unswizzle_128x4_oracle(kw["input_sf"], kw["input"].shape[0], sf_cols)
            kw["output"].copy_(decoded.to(torch.float32))
            return [kw["output"]]

        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.empty_cache"),
        ):
            _call_cutlass_moe_with_oom_retry(
                call,
                input=x,
                output=out,
                input_sf=swz,
                token_selected_experts=torch.zeros(rows, 2, dtype=torch.int32),
                token_final_scales=torch.ones(rows, 2),
            )
        torch.testing.assert_close(out, linear_sf.to(torch.float32))

    def test_malformed_input_sf_fails_closed(self):
        def oom_call(**kw):
            raise MemoryError("CUDA out of memory")

        with (
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.empty_cache"),
        ):
            with self.assertRaisesRegex(RuntimeError, "cannot split swizzled"):
                _call_cutlass_moe_with_oom_retry(
                    oom_call,
                    input=torch.zeros(4, 2),
                    output=torch.zeros(4, 2),
                    input_sf=torch.zeros(5, 4, dtype=torch.uint8),
                    token_selected_experts=torch.zeros(4, 2, dtype=torch.int32),
                    token_final_scales=torch.ones(4, 2),
                )


if __name__ == "__main__":
    unittest.main()
