"""Correctness checks for the fused int4 GEMV kernel.

Run::

    python test_int4.py

The kernel is compared against a straightforward dequantize-then-multiply
reference. Tolerance is float32 accumulation error, not exact equality.
"""

from __future__ import annotations

import torch

from int4_gemv import dequantize, gemv_int4_v4


def check(out_f: int, in_f: int, group: int, rows: int) -> None:
    device = "cuda"
    vals = torch.randint(-8, 8, (out_f, in_f), device=device, dtype=torch.int8)
    lo = (vals[:, 0::2] + 8).to(torch.uint8)
    hi = (vals[:, 1::2] + 8).to(torch.uint8)
    packed = (lo | (hi << 4)).contiguous()
    scales = torch.rand(out_f, in_f // group, device=device,
                        dtype=torch.float16) * 0.02 + 0.001
    x = torch.randn(in_f, device=device)

    y = gemv_int4_v4(x, packed, scales, group=group, rows=rows).flatten()
    ref = dequantize(packed, scales, group) @ x
    err = (y - ref).abs().max().item()
    rel = err / ref.abs().max().item()
    assert rel < 1e-4, f"mismatch for {out_f}x{in_f}: relative {rel:.2e}"
    print(f"ok {out_f}x{in_f} group {group} rows {rows}: relative error {rel:.2e}")


def main() -> int:
    assert torch.cuda.is_available(), "CUDA is required"
    for out_f, in_f, group, rows in [
        (9216, 2560, 64, 4),
        (9216, 2560, 64, 1),
        (2560, 2560, 64, 4),
        (2560, 9216, 64, 4),
        (512, 512, 64, 4),
        (640, 640, 128, 4),
    ]:
        check(out_f, in_f, group, rows)
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
