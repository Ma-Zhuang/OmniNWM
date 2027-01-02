from __future__ import annotations

from dataclasses import dataclass

import torch

BRANCH_NORMAL = 0


BRANCH_CLEAN = 1


BRANCH_NOISY = 2


STREAM_RAYMAP = 0


STREAM_IMG = 1


@dataclass(frozen=True)
class TokenLayout:
    frame: torch.Tensor
    block: torch.Tensor
    branch: torch.Tensor
    stream: torch.Tensor
    global_index: torch.Tensor

    @property
    def seq_len(self) -> int:
        return int(self.global_index.numel())


def _frame_ids(num_frames: int, frame_seqlen: int, device) -> torch.Tensor:
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if frame_seqlen <= 0:
        raise ValueError(f"frame_seqlen must be positive, got {frame_seqlen}")
    return torch.arange(num_frames, device=device, dtype=torch.long).repeat_interleave(frame_seqlen)


def _make_layout(
    *,
    frame: torch.Tensor,
    branch: torch.Tensor,
    stream: torch.Tensor,
    num_frame_per_block: int,
) -> TokenLayout:
    if num_frame_per_block <= 0:
        raise ValueError(f"num_frame_per_block must be positive, got {num_frame_per_block}")
    if not (frame.shape == branch.shape == stream.shape):
        raise ValueError(
            "frame, branch, and stream must have identical shapes: "
            f"frame={tuple(frame.shape)}, branch={tuple(branch.shape)}, stream={tuple(stream.shape)}"
        )
    block = frame // num_frame_per_block
    return TokenLayout(
        frame=frame,
        block=block,
        branch=branch,
        stream=stream,
        global_index=torch.arange(frame.numel(), device=frame.device, dtype=torch.long),
    )


def build_normal_token_layout(
    *,
    num_frames: int,
    frame_seqlen: int,
    num_frame_per_block: int = 1,
    device=None,
) -> TokenLayout:
    device = torch.device("cpu") if device is None else device
    frames = _frame_ids(num_frames, frame_seqlen, device)
    frame = frames.repeat(2)
    branch = torch.full_like(frame, BRANCH_NORMAL)
    stream = torch.cat(
        [
            torch.full_like(frames, STREAM_RAYMAP),
            torch.full_like(frames, STREAM_IMG),
        ],
        dim=0,
    )
    return _make_layout(
        frame=frame,
        branch=branch,
        stream=stream,
        num_frame_per_block=num_frame_per_block,
    )


def build_teacher_forcing_token_layout(
    *,
    num_frames: int,
    frame_seqlen: int,
    num_frame_per_block: int = 1,
    device=None,
) -> TokenLayout:
    device = torch.device("cpu") if device is None else device
    frames = _frame_ids(num_frames, frame_seqlen, device)
    frame = frames.repeat(4)
    branch = torch.cat(
        [
            torch.full_like(frames, BRANCH_CLEAN),
            torch.full_like(frames, BRANCH_NOISY),
            torch.full_like(frames, BRANCH_CLEAN),
            torch.full_like(frames, BRANCH_NOISY),
        ],
        dim=0,
    )
    stream = torch.cat(
        [
            torch.full_like(frames, STREAM_RAYMAP),
            torch.full_like(frames, STREAM_RAYMAP),
            torch.full_like(frames, STREAM_IMG),
            torch.full_like(frames, STREAM_IMG),
        ],
        dim=0,
    )
    return _make_layout(
        frame=frame,
        branch=branch,
        stream=stream,
        num_frame_per_block=num_frame_per_block,
    )


def _allowed_for_types(q_branch: int, q_block: int, k_branch: int, k_block: int) -> bool:
    if q_branch == BRANCH_NORMAL:
        return k_block <= q_block
    if q_branch == BRANCH_CLEAN:
        return k_branch == BRANCH_CLEAN and k_block <= q_block
    if q_branch == BRANCH_NOISY:
        return (k_branch == BRANCH_CLEAN and k_block < q_block) or (
            k_branch == BRANCH_NOISY and k_block == q_block
        )
    raise ValueError(f"unknown branch id {q_branch}")


def _block_token_types(layout: TokenLayout, *, block_size: int) -> list[set[tuple[int, int]]]:
    block = layout.block.detach().cpu().tolist()
    branch = layout.branch.detach().cpu().tolist()
    num_blocks = (layout.seq_len + block_size - 1) // block_size
    out: list[set[tuple[int, int]]] = []
    for block_idx in range(num_blocks):
        start = block_idx * block_size
        end = min(start + block_size, layout.seq_len)
        out.append({(int(branch[i]), int(block[i])) for i in range(start, end)})
    return out


def _ordered_block_indices(rows: list[list[int]], *, width: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    counts = torch.tensor([len(row) for row in rows], device=device, dtype=torch.int32)
    indices = torch.zeros((len(rows), width), device=device, dtype=torch.int32)
    for row_idx, row in enumerate(rows):
        if row:
            indices[row_idx, : len(row)] = torch.tensor(row, device=device, dtype=torch.int32)
    return counts[None, None, :].contiguous(), indices[None, None, :, :].contiguous()


def build_flex_block_mask(layout: TokenLayout, *, block_size=128):
    from torch.nn.attention.flex_attention import BlockMask

    block = layout.block
    branch = layout.branch
    seq_len = layout.seq_len
    device = layout.global_index.device
    q_block_types = _block_token_types(layout, block_size=block_size)
    kv_block_types = q_block_types
    len(q_block_types)
    num_kv_blocks = len(kv_block_types)

    partial_rows: list[list[int]] = []
    full_rows: list[list[int]] = []
    for q_types in q_block_types:
        partial_row: list[int] = []
        full_row: list[int] = []
        for kv_block_idx, k_types in enumerate(kv_block_types):
            allowed = [
                _allowed_for_types(q_branch, q_block, k_branch, k_block)
                for q_branch, q_block in q_types
                for k_branch, k_block in k_types
            ]
            if all(allowed):
                full_row.append(kv_block_idx)
            elif any(allowed):
                partial_row.append(kv_block_idx)
        partial_rows.append(partial_row)
        full_rows.append(full_row)

    def mask_mod(_batch, _head, q_idx, kv_idx):
        valid = (q_idx < seq_len) & (kv_idx < seq_len)
        q_safe = torch.clamp(q_idx, max=seq_len - 1)
        kv_safe = torch.clamp(kv_idx, max=seq_len - 1)
        q_block = block[q_safe]
        k_block = block[kv_safe]
        q_branch = branch[q_safe]
        k_branch = branch[kv_safe]

        normal_allowed = (q_branch == BRANCH_NORMAL) & (k_block <= q_block)
        clean_allowed = (q_branch == BRANCH_CLEAN) & (k_branch == BRANCH_CLEAN) & (k_block <= q_block)
        noisy_allowed = (q_branch == BRANCH_NOISY) & (
            ((k_branch == BRANCH_CLEAN) & (k_block < q_block))
            | ((k_branch == BRANCH_NOISY) & (k_block == q_block))
        )
        return valid & (normal_allowed | clean_allowed | noisy_allowed)

    kv_num_blocks, kv_indices = _ordered_block_indices(partial_rows, width=num_kv_blocks, device=device)
    full_kv_num_blocks, full_kv_indices = _ordered_block_indices(
        full_rows, width=num_kv_blocks, device=device
    )
    return BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
        seq_lengths=(layout.seq_len, layout.seq_len),
    )
