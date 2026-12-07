"""Fused int4 dequantization + GEMV for memory-bound LLM inference.

Weight layout expected here:

* ``packed`` — ``uint8`` tensor of shape ``(out_features, in_features // 2)``.
  Two signed 4-bit values per byte, stored as ``value + 8`` so the whole
  run of nibbles is a single unsigned byte.
* ``scales`` — ``float16`` tensor of shape ``(out_features, in_features / group)``.
  One scale per group of ``group`` input features.

The trick that makes this fast is the input permutation. A naive kernel walks
the input with a stride of 8 (one nibble every 8 bits), and the memory system
cannot coalesce those reads. Instead we pre-shuffle the input vector once per
token into ``(8, groups, group / 8)``, after which every nibble lane is read as
one contiguous run.

Usage::

    from int4_gemv import gemv_int4_v4
    y = gemv_int4_v4(x, packed, scales, group=64, rows=2)

``x`` is ``(in_features,)`` or ``(1, in_features)``, ``y`` is ``(1, 1, out_features)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gemv_int4_v4(
    xp_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    IN: tl.constexpr,
    GROUP: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * ROWS
    offs_r = tl.arange(0, ROWS)
    rows = row0 + offs_r

    wpg: tl.constexpr = GROUP // 8
    WORDS: tl.constexpr = IN // 8

    offs_g = tl.arange(0, BLOCK_G)
    offs_w = tl.arange(0, wpg)

    acc = tl.zeros((ROWS, BLOCK_G), dtype=tl.float32)

    for g0 in range(0, GROUPS, BLOCK_G):
        g = g0 + offs_g
        m = g < GROUPS

        w = tl.load(w_ptr + rows[:, None, None] * WORDS
                    + g[None, :, None] * wpg + offs_w[None, None, :],
                    mask=m[None, :, None], other=0)

        s = tl.zeros((ROWS, BLOCK_G), dtype=tl.float32)
        for j in tl.static_range(8):
            vals = ((w >> (4 * j)) & 0x0F).to(tl.float32) - 8.0
            xj = tl.load(xp_ptr + j * (GROUPS * wpg)
                         + g[None, :, None] * wpg + offs_w[None, None, :],
                         mask=m[None, :, None], other=0.0)
            s += tl.sum(vals * xj, axis=2)

        sc = tl.load(s_ptr + rows[:, None] * GROUPS + g[None, :],
                     mask=m[None, :], other=0.0)
        acc += s * sc

    tl.store(out_ptr + rows, tl.sum(acc, axis=1))


def permute_x(x: torch.Tensor, group: int = 64) -> torch.Tensor:
    """Shuffle the input so that every nibble lane is contiguous in memory."""
    in_f = x.numel()
    groups = in_f // group
    words = group // 8
    xf = x.reshape(-1).to(torch.float32)
    return xf.view(groups, words, 8).permute(2, 0, 1).contiguous()


def prepare(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
            group: int = 64):
    """Everything that does not depend on the row loop: shuffle and cast once."""
    in_f = packed.shape[1] * 2
    return permute_x(x, group), packed.contiguous().view(torch.uint32), \
        scales.to(torch.float32).contiguous(), in_f


def gemv_prepared(xp: torch.Tensor, w32: torch.Tensor, sc: torch.Tensor,
                  in_f: int, group: int = 64, rows: int = 2) -> torch.Tensor:
    """Kernel call only. Use this inside a CUDA graph or a decode loop."""
    out_f = w32.shape[0]
    groups = in_f // group
    block_g = 1
    while block_g < groups:
        block_g *= 2
    out = torch.empty(out_f, device=w32.device, dtype=torch.float32)
    _gemv_int4_v4[(triton.cdiv(out_f, rows),)](
        xp, w32, sc, out,
        IN=in_f, GROUP=group, GROUPS=groups, BLOCK_G=block_g, ROWS=rows,
    )
    return out.view(1, 1, out_f)


def gemv_int4_v4(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
                 group: int = 64, rows: int = 2) -> torch.Tensor:
    """Convenience wrapper: prepare + kernel for a single token."""
    if x.numel() != packed.shape[1] * 2:
        raise ValueError(f"expected {packed.shape[1] * 2} inputs, got {x.numel()}")
    xp, w32, sc, in_f = prepare(x, packed, scales, group)
    return gemv_prepared(xp, w32, sc, in_f, group=group, rows=rows)


def dequantize(packed: torch.Tensor, scales: torch.Tensor, group: int = 64) -> torch.Tensor:
    """Reference dequantization, used by the tests and the benchmark baseline."""
    out_f, half = packed.shape
    in_f = half * 2
    groups = in_f // group
    b = packed.view(torch.uint8)
    low = (b & 0x0F).to(torch.float32) - 8.0
    high = (b >> 4).to(torch.float32) - 8.0
    interleaved = torch.stack([low, high], dim=-1).reshape(out_f, in_f)
    # nibble order inside a byte: first value in the low half
    deq = interleaved.view(out_f, groups, group)
    return (deq * scales.to(torch.float32).unsqueeze(-1)).reshape(out_f, in_f)
