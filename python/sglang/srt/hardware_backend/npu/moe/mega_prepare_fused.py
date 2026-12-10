"""Fused Arch22 MegaMoE route sanitization and padding for top-6 routing."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sanitize_top6(
    ids_ptr, weights_ptr, output_ids, output_weights, output_active,
    ROWS: tl.constexpr, CAPACITY: tl.constexpr,
    ID_RS: tl.constexpr, ID_CS: tl.constexpr,
    WEIGHT_RS: tl.constexpr, WEIGHT_CS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, 8)
    in_output = (row < CAPACITY)[:, None] & (col < 6)[None, :]
    if ROWS > 0:
        in_input = (row < ROWS)[:, None] & (col < 6)[None, :]
        ids = tl.load(ids_ptr + row[:, None] * ID_RS + col[None, :] * ID_CS,
                      in_input, other=0).to(tl.int32)
        weight = tl.load(weights_ptr + row[:, None] * WEIGHT_RS + col[None, :] * WEIGHT_CS,
                         in_input, other=0).to(tl.float32)
        invalid = tl.sum((ids < 0).to(tl.int32), axis=1)
        nonzero = tl.sum((weight != 0).to(tl.int32), axis=1)
        active = (row < ROWS) & (invalid == 0) & (nonzero != 0)
        sanitized_ids = tl.where(active[:, None], ids, col[None, :])
        sanitized_weights = tl.where(active[:, None], weight, 0.0)
    else:
        active = tl.full((BLOCK_ROWS,), False, tl.int1)
        sanitized_ids = tl.broadcast_to(col[None, :], (BLOCK_ROWS, 8))
        sanitized_weights = tl.full((BLOCK_ROWS, 8), 0.0, tl.float32)
    destination = row[:, None] * 6 + col[None, :]
    tl.store(output_ids + destination, sanitized_ids, in_output)
    tl.store(output_weights + destination, sanitized_weights, in_output)
    tl.store(output_active + row, active.to(tl.int8), row < CAPACITY)


def prepare_inputs_reference(x, ids, weights, capacity, is_arch35):
    """The phase8 preparation, retained for unsupported input shapes and comparison."""
    rows, topk = ids.shape
    ids = ids.to(torch.int32).contiguous()
    weights = weights.float().contiguous()
    active = (ids >= 0).all(dim=-1) & (weights != 0).any(dim=-1)
    dummy_ids = torch.arange(topk, device=ids.device, dtype=torch.int32)
    ids = torch.where(active[:, None], ids, dummy_ids)
    weights = torch.where(active[:, None], weights, 0)
    if is_arch35:
        x = torch.where(active[:, None], x, 0)
    padded_rows = max(rows, 1) if is_arch35 else capacity
    pad = padded_rows - rows
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        ids = torch.cat((ids, dummy_ids.expand(pad, topk)), dim=0)
        weights = F.pad(weights, (0, 0, 0, pad))
        active = torch.cat((active, active.new_zeros((pad,))))
    return x.contiguous(), ids, weights, None if is_arch35 else active.to(torch.int8)


def prepare_inputs(x, ids, weights, capacity, is_arch35):
    """Keep activation padding and route output ABI identical to phase8."""
    rows, topk = ids.shape
    if (
        is_arch35
        or topk != 6
        or capacity not in (96, 120, 126, 132, 144, 192, 256)
        or not 0 <= rows <= capacity
        or x.shape[0] != rows
        or weights.shape != ids.shape
        or not x.device == ids.device == weights.device
        or x.device.type != 'npu'
        or ids.dtype not in (torch.int32, torch.int64)
        or weights.dtype not in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return prepare_inputs_reference(x, ids, weights, capacity, is_arch35)

    prepared_ids = torch.empty((capacity, 6), dtype=torch.int32, device=ids.device)
    prepared_weights = torch.empty((capacity, 6), dtype=torch.float32, device=ids.device)
    prepared_active = torch.empty((capacity,), dtype=torch.int8, device=ids.device)
    block_rows = 16
    _sanitize_top6[(triton.cdiv(capacity, block_rows),)](
        # Empty inputs have null addresses. The ROWS=0 specialization does not read them.
        ids if rows else prepared_ids, weights if rows else prepared_weights,
        prepared_ids, prepared_weights, prepared_active, rows, capacity,
        *ids.stride(), *weights.stride(), block_rows,
    )
    if rows != capacity:
        x = F.pad(x, (0, 0, 0, capacity - rows))
    return x.contiguous(), prepared_ids, prepared_weights, prepared_active
