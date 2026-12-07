"""4-битный GEMV для генерации токенов: распаковка и умножение за один проход.

Раскладка весов, которую ждёт ядро:

* ``packed`` - тензор ``uint8`` формы ``(out_features, in_features // 2)``.
  Два знаковых 4-битных значения в байте, записаны как ``значение + 8``,
  поэтому весь поток полубайтов - это один беззнаковый байт.
* ``scales`` - тензор ``float16`` формы ``(out_features, in_features / group)``.
  Один масштаб на группу из ``group`` входных признаков.

Секрет скорости - перестановка входа. Прямолинейное ядро идёт по входу с шагом
8 (один полубайт через каждые 8 бит), и подсистема памяти не может склеить
такие чтения. Мы заранее один раз на токен переставляем вектор в
``(8, groups, group / 8)``, после чего каждая дорожка полубайтов читается
непрерывным куском.

Использование::

    from int4_gemv import gemv_int4_v4
    y = gemv_int4_v4(x, packed, scales, group=64, rows=4)

``x`` - ``(in_features,)`` или ``(1, in_features)``, ``y`` - ``(1, 1, out_features)``.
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
    """Переставляет вход так, чтобы каждая дорожка полубайтов шла подряд."""
    in_f = x.numel()
    groups = in_f // group
    words = group // 8
    xf = x.reshape(-1).to(torch.float32)
    return xf.view(groups, words, 8).permute(2, 0, 1).contiguous()


def prepare(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
            group: int = 64):
    """Всё, что не зависит от строк: перестановка входа и приведение масштабов."""
    in_f = packed.shape[1] * 2
    return permute_x(x, group), packed.contiguous().view(torch.uint32), \
        scales.to(torch.float32).contiguous(), in_f


def gemv_prepared(xp: torch.Tensor, w32: torch.Tensor, sc: torch.Tensor,
                  in_f: int, group: int = 64, rows: int = 4) -> torch.Tensor:
    """Только вызов ядра. Используйте внутри CUDA-графа или цикла генерации."""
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
                 group: int = 64, rows: int = 4) -> torch.Tensor:
    """Удобная обёртка: подготовка плюс ядро для одного токена."""
    if x.numel() != packed.shape[1] * 2:
        raise ValueError(f"ожидалось {packed.shape[1] * 2} входов, получено {x.numel()}")
    xp, w32, sc, in_f = prepare(x, packed, scales, group)
    return gemv_prepared(xp, w32, sc, in_f, group=group, rows=rows)


def dequantize(packed: torch.Tensor, scales: torch.Tensor, group: int = 64) -> torch.Tensor:
    """Эталонная распаковка: для тестов и базовой линии в бенчмарке."""
    out_f, half = packed.shape
    in_f = half * 2
    groups = in_f // group
    b = packed.view(torch.uint8)
    low = (b & 0x0F).to(torch.float32) - 8.0
    high = (b >> 4).to(torch.float32) - 8.0
    interleaved = torch.stack([low, high], dim=-1).reshape(out_f, in_f)
    # порядок полубайтов в байте: первое значение в младшей половине
    deq = interleaved.view(out_f, groups, group)
    return (deq * scales.to(torch.float32).unsqueeze(-1)).reshape(out_f, in_f)

