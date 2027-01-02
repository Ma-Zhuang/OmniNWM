from __future__ import annotations

import torch


def _frame_block_index(num_frames: int, num_frame_per_block: int, device) -> torch.Tensor:
    """Return a [num_frames] long tensor mapping each frame -> its block index."""
    frames = torch.arange(num_frames, device=device)
    return frames // num_frame_per_block


def build_blockwise_causal_mask(
    num_frames: int,
    frame_seqlen: int,
    num_streams: int = 2,
    num_frame_per_block: int = 1,
    device=None,
    dtype=torch.bool,
) -> torch.Tensor:
    """Build a boolean attention mask for block-wise causal attention.

    Args:
        num_frames: number of latent temporal frames T.
        frame_seqlen: number of tokens per frame per stream = H*W (after patch).
        num_streams: how many concatenated streams share the sequence. For the
            single-stream block (raymap concatenated with img) this is 2; for the
            double-stream block we call it per-stream then stitch, so pass 1.
        num_frame_per_block: 1 => frame-wise causal, k => chunk-wise.
        device: torch device.
        dtype: torch.bool returns a boolean "allowed" mask (True = attend);
            pass a float dtype to instead get an additive mask (0 / -inf).

    Returns:
        A [L, L] tensor with L = num_streams * num_frames * frame_seqlen.
        If dtype is bool: mask[q, k] == True means query q may attend to key k.
        Else: mask[q, k] == 0 if allowed else -inf.
    """
    block_of_frame = _frame_block_index(num_frames, num_frame_per_block, device)  # [T]
    # Per-stream, per-token block id. Token order inside a stream is frame-major.
    tok_block = block_of_frame.repeat_interleave(frame_seqlen)  # [T*frame_seqlen]
    # Replicate across streams (raymap, img, ...) so that token i in any stream
    # carries the same block id as its frame.
    tok_block = tok_block.repeat(num_streams)  # [L]

    q_block = tok_block[:, None]  # [L, 1]
    k_block = tok_block[None, :]  # [1, L]
    allowed = k_block <= q_block  # block-wise causal: keys in <= query's block

    if dtype == torch.bool:
        return allowed
    add_mask = torch.zeros_like(allowed, dtype=dtype)
    add_mask.masked_fill_(~allowed, float("-inf"))
    return add_mask


def build_teacher_forcing_causal_mask(
    num_frames: int,
    frame_seqlen: int,
    num_frame_per_block: int = 1,
    segment_branches: tuple[str, ...] = ("clean", "noisy", "clean", "noisy"),
    device=None,
    dtype=torch.bool,
) -> torch.Tensor:
    """Build a clean/noisy teacher-forcing causal attention mask.

    Each segment is frame-major with length ``num_frames * frame_seqlen``. For
    the current MMDiT doubled raymap/img input, the attention sequence is:
        clean_ray, noisy_ray, clean_img, noisy_img
    represented by ``segment_branches=("clean", "noisy", "clean", "noisy")``.
    """
    valid = {"clean", "noisy"}
    invalid = [branch for branch in segment_branches if branch not in valid]
    if invalid:
        raise ValueError(f"segment_branches must contain only {valid}: {segment_branches}")

    block_of_frame = _frame_block_index(num_frames, num_frame_per_block, device)
    segment_blocks = block_of_frame.repeat_interleave(frame_seqlen)

    token_blocks = []
    token_is_noisy = []
    for branch in segment_branches:
        token_blocks.append(segment_blocks)
        token_is_noisy.append(
            torch.full(
                (num_frames * frame_seqlen,),
                branch == "noisy",
                device=device,
                dtype=torch.bool,
            )
        )

    token_blocks = torch.cat(token_blocks, dim=0)
    token_is_noisy = torch.cat(token_is_noisy, dim=0)

    q_block = token_blocks[:, None]
    k_block = token_blocks[None, :]
    q_is_noisy = token_is_noisy[:, None]
    k_is_noisy = token_is_noisy[None, :]

    clean_query = ~q_is_noisy
    clean_key = ~k_is_noisy
    noisy_query = q_is_noisy
    noisy_key = k_is_noisy

    clean_allowed = clean_query & clean_key & (k_block <= q_block)
    noisy_allowed = noisy_query & ((clean_key & (k_block < q_block)) | (noisy_key & (k_block == q_block)))
    allowed = clean_allowed | noisy_allowed

    if dtype == torch.bool:
        return allowed
    add_mask = torch.zeros_like(allowed, dtype=dtype)
    add_mask.masked_fill_(~allowed, float("-inf"))
    return add_mask
