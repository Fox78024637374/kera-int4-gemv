# Fitting a 4B model into 6 GB of VRAM

Notes from building a local assistant on a gaming laptop, without cloud APIs
and without swapping the model for a smaller one.

## The constraint

The machine is an RTX 3060 Laptop with 6 GB of VRAM. The desktop compositor
takes about 1 GB before anything starts, so the real budget is closer to 5 GB.
The model is a 4B hybrid-attention LLM in bf16: roughly 8.7 GB. It does not fit.

The usual advice is to use a smaller model. That is a different product. We
wanted the larger one, so the work was about the budget, not the model.

## Decoding is a bandwidth problem

At batch size 1, generating one token reads every weight in the model exactly
once. There is no reuse, no batching trick, no compute to hide behind. The
question is not "how fast can the GPU multiply", it is "how many bytes must
cross the memory bus per token".

That reframing is what made the rest possible.

| Format | 4B model size | Bytes per token |
|---|---|---|
bf16 | ~8.7 GB | 8.7 GB |
int8 | ~4.4 GB | 4.4 GB |
int4 + group scales | ~2.7 GB | 2.7 GB |

At 2.7 GB per token, 25 tokens/s means 67 GB/s sustained — a fifth of what the
card can do. There is headroom, but it is spent on norms, attention, the output
head and kernel launch overhead.

## Four things that worked

### 1. 4-bit weights with per-group scales

Post-training quantization with calibration. Each group of 64 input features
shares one scale; weights are signed 4-bit values, two per byte. The scale
table is negligible (a few hundred kilobytes per layer) and the weights shrink
by 3.75×. Calibration matters: naive rounding at this bit width visibly damages
the model, calibrated quantization does not.

### 2. A fused dequantize-and-multiply kernel

The obvious implementation dequantizes a layer to FP32 and then calls a normal
matmul. That doubles the memory traffic and allocates 94 MB per layer.

The kernel instead reads packed bytes, unpacks nibbles in registers, multiplies,
and accumulates — the FP32 weight never exists in memory. This is not novel in
itself; the part that took the longest was memory access. A 4-bit matrix stores
one nibble every four bits, so a straightforward kernel walks the input with a
stride of eight and the memory system cannot coalesce the reads. Pre-shuffling
the input vector once per token, so that each nibble lane becomes a contiguous
run, was worth about a 2× difference on this card.

Measured on a 9216×2560 matrix, single token: 128.8 µs for the int4 path
against 292.6 µs for fp16 weights — 2.27× faster in wall-clock time, even
though the kernel itself reaches only about a third of the card's peak
bandwidth. Fewer bytes beat better bytes.

### 3. CUDA graphs for the decode loop

Each token runs a few hundred small kernels. Launch overhead on Windows is
tens of microseconds per kernel, which at 25 tokens/s adds up to a serious
fraction of the token budget. Capturing the whole decode step as a graph and
replaying it removes that overhead almost entirely.

The cost is rigidity: shapes must be static, and any change to the graph means
re-capturing. For a chat loop with fixed context that is fine.

### 4. A ring-buffer KV window

The KV cache is the other consumer that grows with conversation. Instead of
letting it grow, the cache is a ring buffer of fixed size (512 tokens by
default) and the attention mask is a static table indexed by absolute position.
Older tokens fall out of the window; the mask table is precomputed up to the
maximum context length, so no per-token mask construction is needed.

Quality cost: the model cannot recall details older than the window. That is
what the memory system is for — it surfaces relevant facts into the prompt
instead of relying on raw context.

### 5. Prompt blocks

The last piece is not about the kernel. Re-sending the full system prompt,
memory block and history every turn made the prefill dominate latency —
7 to 39 seconds in early measurements, because prefill is compute-bound and
this model is slow at it.

Instead the conversation is split into blocks of N turns. The system prompt and
memory are prefilled once at the start of a block; subsequent turns only append
the new user message and the assistant prefix. Prefill dropped to 0.5–1.5 s per
turn, which is the difference between "usable" and "unusable".

## Results

On the 6 GB laptop, with the 4-bit model and the techniques above:

| Metric | Value |
|---|---|
Model size in VRAM | 2.7 GB |
Decode speed | 20–25 tokens/s |
Time per reply | 0.5–1.5 s |
Prompt prefill per turn | 0.2–0.5 s |

Adding a voice model (XTTS, 1.9 GB) fits alongside it; the total stays under
5 GB, which is why the project can run with the desktop open.

## What did not work

- **2-bit weights.** The size was great (about 1 GB), the model was not.
  At 2 bits a 4B model loses too much instruction-following to be worth it.
  The quality cliff is steep and it is not the kind of degradation you can
  prompt your way out of.
- **fp16 for the voice model.** Half precision halves its memory, but the
  library used for synthesis mixes dtypes at several layer boundaries (audio
  encoders, convolutions, normalization) and fixing all of them safely is more
  invasive than the saving is worth.
- **Offloading layers to CPU.** It works, and it frees VRAM, but one core ends
  up saturated during generation and the token rate drops 2–3×. The laptop
  becomes unpleasant to use, which defeats the point.
- **Speculative decoding.** It speeds up generation but adds a draft model,
  which costs memory — the opposite of what was needed.

## Lessons

1. Measure the budget before optimizing. The first surprise was that the model
   was not the only thing in VRAM: the output head and the embedding table
   were a quarter of it, and the voice model was half the total.
2. Shrinking the vocabulary was the single cheapest win. A 248k-token
   multilingual vocabulary costs 0.64 GB in the output head alone; most of it
   is scripts the assistant never uses.
3. Per-byte efficiency is not the metric. A kernel that reads fewer bytes at
   lower bandwidth beats a fast kernel reading more bytes.
4. The latency budget belongs to prefill, not decode, until you fix the prompt
   handling. This is easy to miss because everyone benchmarks tokens/s.

## Repository

The kernel from section 2 is published in this repository under MIT: fused
int4 dequantization plus GEMV, with a benchmark that reproduces the numbers
above on any CUDA card.
