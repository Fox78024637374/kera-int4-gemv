# int4-gemv — fused 4-bit GEMV for LLM decoding

Single-token matrix-vector product with 4-bit weights, dequantized on the fly
inside the kernel. Built for the case where a model does not fit into VRAM and
you would rather stream fewer bytes than buy a bigger GPU.

The kernel fuses three things that are usually separate:

1. reading packed 4-bit weights,
2. dequantizing them (value + group scale),
3. multiplying by the input vector.

No intermediate FP32 weight matrix is ever materialized, so the only traffic is
the packed weights plus a tiny scale table.

## Why this exists

Autoregressive decoding at batch 1 is memory-bandwidth bound: every token reads
the entire weight matrix once. The number of bytes per token is the budget.

| Weight format | Bytes per 9216×2560 matrix |
|---|---|
fp16 | 47.2 MB |
int4 + group scales | 13.3 MB |

3.5× fewer bytes, same math. That is the whole trick.

## Results

RTX 3060 Laptop, 6 GB, CUDA 12.4, PyTorch 2.6, Triton 3.9.
Matrix 9216×2560, group size 64, single token.

| Path | Latency | Effective read bandwidth |
|---|---|---|
fused int4 GEMV | **128.8 µs** | 103 GB/s |
fp16 weights (`torch` matmul) | 292.6 µs | 161 GB/s |
Speedup | **2.27×** | |

Note the second column: the int4 kernel is *slower per byte* than cuBLAS is on
fp16 — it reaches about a third of the card's peak. It still wins by 2.3× in
wall-clock time because it reads 3.75× fewer bytes. When you are bandwidth
bound, moving less data beats moving it efficiently.

Inside a real 4B model (2.7 GB of int4 weights, same laptop) this comes out at
**20–25 tokens/s** end to end, which is what makes a 6 GB laptop usable for a
local assistant.

## Install

```bash
pip install -r requirements.txt
```

CUDA is required. Tested on Linux and Windows (WSL not needed).

## Usage

```python
import torch
from int4_gemv import gemv_int4_v4

out_features, in_features, group = 9216, 2560, 64

packed = torch.randint(0, 256, (out_features, in_features // 2),
                       dtype=torch.uint8, device="cuda")
scales = torch.rand(out_features, in_features // group,
                    dtype=torch.float16, device="cuda")
x = torch.randn(in_features, device="cuda")

y = gemv_int4_v4(x, packed, scales, group=group, rows=4)   # (1, 1, out_features)
```

For decode loops, hoist the per-token preparation out of the hot path:

```python
from int4_gemv import prepare, gemv_prepared

xp, w32, sc32, in_f = prepare(x, packed, scales, group)
y = gemv_prepared(xp, w32, sc32, in_f, group=group, rows=4)
```

## Benchmark

```
python bench.py
python bench.py --out 9216 --in 2560 --group 64 --rows 4
```

The benchmark checks the kernel against a reference dequantization, then times
both eager calls and CUDA-graph replays (graph replay is what a decode loop
actually does).

Hand-picked `rows` values matter: 1–8 are all within noise, 32 and above fall
off a cliff. See `results.md`.

## Limitations

- GEMV only: a single token per call. For prefill (many tokens) dequantize once
  and use a normal matmul.
- Nibble layout is fixed: two signed values per byte, `value + 8`, low nibble
  first.
- Group size is a compile-time constant per shape; 64 works well for 2560-wide
  hidden states.
- Tested on Ampere and Ada. On Hopper, native FP4 tensor cores will beat this.

## License

MIT. See `LICENSE`.

