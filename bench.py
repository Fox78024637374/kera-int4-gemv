"""Бенчмарк 4-битного GEMV.

Меряет скорость на одном токене (батч 1) - именно это важно для генерации:
вся работа упирается в то, как быстро веса вычитываются из видеопамяти.

Запуск::

    python bench.py                      # формы по умолчанию от модели 4B
    python bench.py --out 9216 --in 2560 --group 64
"""

from __future__ import annotations

import argparse

import torch

from int4_gemv import dequantize, gemv_int4_v4, gemv_prepared, prepare


def pack_random(out_f: int, in_f: int, group: int, device: str):
    """Случайные 4-битные веса в той раскладке, которую ждёт ядро."""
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
    """Замер через повтор CUDA-графа: без накладных расходов на запуск."""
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
    ap.add_argument("--out", type=int, default=9216, help="выходных нейронов")
    ap.add_argument("--in", dest="in_f", type=int, default=2560, help="входных признаков")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--rows", type=int, default=4)
    args = ap.parse_args()

    device = "cuda"
    out_f, in_f, group = args.out, args.in_f, args.group

    packed, scales, ref = pack_random(out_f, in_f, group, device)
    x = torch.randn(in_f, device=device)

    # проверка точности
    y = gemv_int4_v4(x, packed, scales, group=group, rows=args.rows).flatten()
    ref_deq = dequantize(packed, scales, group)
    y_ref = ref_deq @ x
    err = (y - y_ref).abs().max().item()
    rel = err / y_ref.abs().max().item()

    weight_bytes = packed.numel() + scales.numel() * 4
    xp, w32, sc32, in_f = prepare(x, packed, scales, group)
    ms_int4 = timeit(lambda: gemv_prepared(xp, w32, sc32, in_f, group=group, rows=args.rows))
    gbs_int4 = weight_bytes / (ms_int4 * 1e-3) / 1e9

    # базовая линия: те же веса в fp16 (столько читает обычное ядро)
    w16 = ref_deq.half()
    ms_fp16 = timeit(lambda: (w16 @ x.half()))
    fp16_bytes = w16.numel() * 2
    gbs_fp16 = fp16_bytes / (ms_fp16 * 1e-3) / 1e9

    print(f"форма: {out_f} x {in_f}, группа {group}, rows {args.rows}")
    print(f"максимальная ошибка против эталона: {err:.4f} (относительная {rel:.2e})")
    print()
    print(f"int4 ядро      : {ms_int4 * 1000:7.1f} мкс | {gbs_int4:6.1f} ГБ/с | "
          f"{weight_bytes / 1e6:6.2f} МБ на вызов")
    print(f"веса в fp16    : {ms_fp16 * 1000:7.1f} мкс | {gbs_fp16:6.1f} ГБ/с | "
          f"{fp16_bytes / 1e6:6.2f} МБ на вызов")
    print(f"ускорение (обычный вызов): {ms_fp16 / ms_int4:.2f}x")
    print()

    ms_int4_g = graph_time(lambda: gemv_prepared(xp, w32, sc32, in_f, group=group, rows=args.rows))
    ms_fp16_g = graph_time(lambda: (w16 @ x.half()))
    print(f"граф int4      : {ms_int4_g * 1000:7.1f} мкс | {weight_bytes / (ms_int4_g * 1e-3) / 1e9:6.1f} ГБ/с")
    print(f"граф fp16      : {ms_fp16_g * 1000:7.1f} мкс | {fp16_bytes / (ms_fp16_g * 1e-3) / 1e9:6.1f} ГБ/с")
    print(f"ускорение (граф): {ms_fp16_g / ms_int4_g:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
