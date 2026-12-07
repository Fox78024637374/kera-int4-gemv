"""Benchmark for the fused int4 GEMV kernel.

Measures single-token (batch 1) throughput, which is what matters for
autoregressive decoding: the workload is entirely limited by how fast the
weights can be streamed out of VRAM.

Run::

    python bench.py                      # default shapes from a 4B model
    python bench.py --out 9216 --in 2560 --group 64
"""

from __future__ import annotations

import argparse
import time

import torch

from int4_gemv import dequantize, gemv_int4_v4, gemv_prepared, prepare


def pack_random(out_f: int, in_f: int, group: int, device: str):
    """Random int4 weights in the layout the kernel expects."""
    vals = torch.randint(-8, 8, (out_f, in_f), device=device, dtype=torch.int8)
    lo = (vals[:, 0::2] + 8).to(torch.uint8)
    hi = (vals[:, 1::2] + 8).to(torch.uint8)
    packed = (lo | (hi << 4)).contiguous()
    groups = in_f // group
    scales = torch.rand(out_f, groups, device=device, dtype=torch.float16) * 0.02 + 0.001
    return packed, scales, vals


def timeit(fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def graph_time(fn, iters: int = 200) -> float:
    """Measure with CUDA graph replay: removes per-call launch overhead."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=int, default=9216, help="output features")
    ap.add_argument("--in", dest="in_f", type=int, default=2560, help="input features")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--rows", type=int, default=4)
    args = ap.parse_args()

    device = "cuda"
    out_f, in_f, group = args.out, args.in_f, args.group

    packed, scales, ref = pack_random(out_f, in_f, group, device)
    x = torch.randn(in_f, device=device)

    # correctness
    y = gemv_int4_v4(x, packed, scales, group=group, rows=args.rows).flatten()
    ref_deq = dequantize(packed, scales, group)
    y_ref = ref_deq @ x
    err = (y - y_ref).abs().max().item()
    rel = err / y_ref.abs().max().item()

    weight_bytes = packed.numel() + scales.numel() * 4
    xp, w32, sc32, in_f = prepare(x, packed, scales, group)
    ms_int4 = timeit(lambda: gemv_prepared(xp, w32, sc32, in_f, group=group, rows=args.rows))
    gbs_int4 = weight_bytes / (ms_int4 * 1e-3) / 1e9

    # fp16 baseline: same weights, dequantized once (what a normal kernel reads)
    w16 = ref_deq.half()
    ms_fp16 = timeit(lambda: (w16 @ x.half()))
    fp16_bytes = w16.numel() * 2
    gbs_fp16 = fp16_bytes / (ms_fp16 * 1e-3) / 1e9

    print(f"shape: {out_f} x {in_f}, group {group}, rows {args.rows}")
    print(f"max abs error vs reference: {err:.4f} (relative {rel:.2e})")
    print()
    print(f"int4 fused GEMV : {ms_int4 * 1000:7.1f} us | {gbs_int4:6.1f} GB/s | "
          f"{weight_bytes / 1e6:6.2f} MB per call")
    print(f"fp16 weights    : {ms_fp16 * 1000:7.1f} us | {gbs_fp16:6.1f} GB/s | "
          f"{fp16_bytes / 1e6:6.2f} MB per call")
    print(f"speedup (eager): {ms_fp16 / ms_int4:.2f}x")
    print()

    ms_int4_g = graph_time(lambda: gemv_prepared(xp, w32, sc32, in_f, group=group, rows=args.rows))
    ms_fp16_g = graph_time(lambda: (w16 @ x.half()))
    print(f"graph int4      : {ms_int4_g * 1000:7.1f} us | {weight_bytes / (ms_int4_g * 1e-3) / 1e9:6.1f} GB/s")
    print(f"graph fp16      : {ms_fp16_g * 1000:7.1f} us | {fp16_bytes / (ms_fp16_g * 1e-3) / 1e9:6.1f} GB/s")
    print(f"speedup (graph): {ms_fp16_g / ms_int4_g:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
