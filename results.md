# Measurements

Hardware: RTX 3060 Laptop GPU, 6 GB VRAM (desktop compositor holds ~0.9 GB),
CUDA 12.4, PyTorch 2.6.0+cu124, Triton 3.9.0, Windows 11.

Method: 20 warmup calls, 200 timed iterations, CUDA events, median of runs.
`graph` rows replay a captured CUDA graph, which removes per-call launch
overhead — that is what a decode loop does in practice.

## Rows sweep

Matrix 9216×2560, group 64, graph replay.

| `rows` | Latency | Effective bandwidth |
|---|---|---|
1 | 129.1 µs | 102.8 GB/s |
2 | 166.9 µs | 79.5 GB/s |
4 | 128.0 µs | 103.7 GB/s |
8 | 141.5 µs | 93.8 GB/s |
16 | 140.8 µs | 94.3 GB/s |
32 | 2252.8 µs | 5.9 GB/s |
64 | 3059.0 µs | 4.3 GB/s |

Each program handles `rows` output features. Beyond 16 the per-block work
explodes and occupancy collapses — hence the cliff.

## int4 vs fp16 weights

| Path | Latency | Bytes read |
|---|---|---|
fused int4 GEMV (`rows=4`) | 128.8 µs | 13.27 MB |
fp16 (`torch` matmul) | 292.6 µs | 47.19 MB |

Kernel reads a third of the card's peak bandwidth, but the byte advantage
dominates: 2.27× faster in wall-clock time.

## Correctness

`bench.py` compares against a reference dequantization. Maximum absolute error
is `0.0000` and relative error is ~2.5e-7, i.e. float32 accumulation error.

## End-to-end

A 4B model quantized to 4 bits occupies 2.7 GB. Streaming it per token at
20–25 tokens/s means roughly 60–70 GB/s sustained through the whole stack
(attention, MLP, head), about a fifth of the card's peak. The gap comes from
everything that is not the kernel: norms, activations, attention, and the
output head.

## Notes on why the fp16 baseline is "faster per byte"

cuBLAS is extremely well tuned for fp16 GEMV, and the fp16 matrix fits in a
different cache/occupancy regime than the Triton kernel. Do not read the GB/s
column as "our kernel is inefficient" — read it as "the byte count is what
matters". At 6 GB of VRAM, fitting the model at all is worth more than
squeezing the last 10% of bandwidth.
