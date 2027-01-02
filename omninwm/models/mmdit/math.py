import os
from typing import Tuple

import torch
from einops import rearrange
from torch import Tensor
from torch.nn.attention.flex_attention import flex_attention

from omninwm.models.mmdit.kv_cache import PairedAttentionWorkspace

_flex_attention_compile_mode = os.environ.get(
    "OMNINWM_FLEX_ATTENTION_COMPILE_MODE",
    "max-autotune-no-cudagraphs",
)


if _flex_attention_compile_mode.lower() in ("", "default", "none"):
    _flex_attention_compile_mode = None


def _parse_flex_attention_kernel_options() -> dict[str, object] | None:
    raw_options = os.environ.get("OMNINWM_FLEX_ATTENTION_KERNEL_OPTIONS", "").strip()
    if not raw_options:
        return None

    allowed_keys = {
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_M1",
        "BLOCK_N1",
        "BLOCK_M2",
        "BLOCK_N2",
        "BLOCKS_ARE_CONTIGUOUS",
        "ROWS_GUARANTEED_SAFE",
        "PRESCALE_QK",
        "FORCE_USE_FLEX_ATTENTION",
        "SKIP_MASK_SCORE",
    }
    options: dict[str, object] = {}
    for item in raw_options.split(","):
        key, sep, value = item.strip().partition("=")
        if not sep:
            raise ValueError(
                f"OMNINWM_FLEX_ATTENTION_KERNEL_OPTIONS must be comma-separated key=value pairs; got {item!r}"
            )
        key = key.strip()
        value = value.strip()
        if key not in allowed_keys:
            raise ValueError(
                "Unsupported OMNINWM_FLEX_ATTENTION_KERNEL_OPTIONS key "
                f"{key!r}; allowed keys are {sorted(allowed_keys)}"
            )
        if value.lower() in ("true", "false"):
            options[key] = value.lower() == "true"
            continue
        try:
            options[key] = int(value)
        except ValueError:
            try:
                options[key] = float(value)
            except ValueError:
                options[key] = value
    return options


_flex_attention_kernel_options = _parse_flex_attention_kernel_options()


compiled_flex_attention = torch.compile(
    flex_attention,
    dynamic=False,
    mode=_flex_attention_compile_mode,
)


try:
    from flash_attn_interface import flash_attn_func as flash_attn_func_v3

    SUPPORT_FA3 = True
except ImportError:
    SUPPORT_FA3 = False


def flash_attn_func(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    if SUPPORT_FA3:
        return flash_attn_func_v3(q, k, v)[0]
    from flash_attn import flash_attn_func as flash_attn_func_v2

    return flash_attn_func_v2(q, k, v)


def _attention_read_append_first_of_two(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    kv_cache,
    cache_frame_id: int | None,
) -> Tensor:
    """Run two causal frames while appending only the first frame's K/V.

    The packed MMDiT sequence has two streams and two temporal frames ordered
    as ``[ray_0, ray_1, image_0, image_1]``. Frame 0 sees the old cache and
    itself. It is then appended (including rolling-window eviction), after
    which frame 1 sees the updated cache and itself. This is the same
    visibility as two sequential frame forwards, but keeps their surrounding
    projections and SP collectives in one model forward.
    """
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            "paired KV attention requires matching q/k/v shapes, "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    sequence_length = int(q.shape[2])
    if sequence_length % 4 != 0:
        raise ValueError(
            "paired KV attention expects [ray_0, ray_1, image_0, image_1] "
            f"with equal token counts, got sequence length {sequence_length}"
        )
    stream_frame_tokens = sequence_length // 4
    current_frame_tokens = 2 * stream_frame_tokens
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.device != kv_cache.k.device:
            raise ValueError(
                f"{name}/cache device mismatch: {name}={tensor.device}, cache={kv_cache.k.device}"
            )
        if tensor.dtype != kv_cache.k.dtype:
            raise ValueError(f"{name}/cache dtype mismatch: {name}={tensor.dtype}, cache={kv_cache.k.dtype}")

    def split_frames(x: Tensor) -> tuple[Tensor, Tensor]:
        ray_0, ray_1, image_0, image_1 = torch.split(
            x,
            stream_frame_tokens,
            dim=2,
        )
        return (
            torch.cat((ray_0, image_0), dim=2),
            torch.cat((ray_1, image_1), dim=2),
        )

    clean_history_capacity_frames = kv_cache.clean_history_capacity_frames
    tokens_per_frame = kv_cache.tokens_per_frame
    rolling_cache_is_full = (
        kv_cache.batch_paired_attention
        and kv_cache.is_rolling
        and clean_history_capacity_frames is not None
        and tokens_per_frame == current_frame_tokens
        and kv_cache.length == int(clean_history_capacity_frames) * int(tokens_per_frame)
    )
    if rolling_cache_is_full:
        batch_size, num_heads, _, head_dim = q.shape
        old_cache_length = int(kv_cache.length)
        visible_tokens = old_cache_length + current_frame_tokens
        workspace = kv_cache._paired_attention_workspace
        if workspace is None:
            workspace = PairedAttentionWorkspace()
            kv_cache._paired_attention_workspace = workspace
        q_batch, k_batch, v_batch = workspace.reserve(
            batch_size=batch_size,
            num_heads=num_heads,
            query_tokens=current_frame_tokens,
            kv_tokens=visible_tokens,
            head_dim=head_dim,
            device=q.device,
            dtype=q.dtype,
        )

        def copy_frame(
            destination: Tensor,
            source: Tensor,
            frame_offset: int,
        ) -> None:
            ray_start = frame_offset * stream_frame_tokens
            image_start = (2 + frame_offset) * stream_frame_tokens
            destination[:, :stream_frame_tokens].copy_(
                source[
                    :,
                    :,
                    ray_start : ray_start + stream_frame_tokens,
                ].transpose(1, 2)
            )
            destination[:, stream_frame_tokens:].copy_(
                source[
                    :,
                    :,
                    image_start : image_start + stream_frame_tokens,
                ].transpose(1, 2)
            )

        clean_batch = slice(0, batch_size)
        current_batch = slice(batch_size, 2 * batch_size)
        copy_frame(q_batch[clean_batch], q, 0)
        copy_frame(q_batch[current_batch], q, 1)

        k_batch[clean_batch, :old_cache_length].copy_(kv_cache.k[:, :, :old_cache_length].transpose(1, 2))
        v_batch[clean_batch, :old_cache_length].copy_(kv_cache.v[:, :, :old_cache_length].transpose(1, 2))
        copy_frame(k_batch[clean_batch, old_cache_length:], k, 0)
        copy_frame(v_batch[clean_batch, old_cache_length:], v, 0)

        clean_k = k_batch[
            clean_batch,
            old_cache_length:,
        ].transpose(1, 2)
        clean_v = v_batch[
            clean_batch,
            old_cache_length:,
        ].transpose(1, 2)
        kv_cache.append_current(
            clean_k,
            clean_v,
            frame_id=cache_frame_id,
        )
        if kv_cache.length != old_cache_length:
            raise RuntimeError("full rolling KV cache changed length while appending the clean frame")

        k_batch[current_batch, :old_cache_length].copy_(kv_cache.k[:, :, :old_cache_length].transpose(1, 2))
        v_batch[current_batch, :old_cache_length].copy_(kv_cache.v[:, :, :old_cache_length].transpose(1, 2))
        copy_frame(k_batch[current_batch, old_cache_length:], k, 1)
        copy_frame(v_batch[current_batch, old_cache_length:], v, 1)

        x = flash_attn_func(q_batch, k_batch, v_batch)
        x_0 = x[clean_batch]
        x_1 = x[current_batch]
        ray_0, image_0 = x_0.split(stream_frame_tokens, dim=1)
        ray_1, image_1 = x_1.split(stream_frame_tokens, dim=1)
        return rearrange(
            torch.cat((ray_0, ray_1, image_0, image_1), dim=1),
            "B L H D -> B L (H D)",
        )

    q_0, q_1 = split_frames(q)
    k_0, k_1 = split_frames(k)
    v_0, v_1 = split_frames(v)

    read_k_0, read_v_0 = kv_cache.read_with_current(k_0, v_0)
    x_0 = flash_attn_func(
        q_0.transpose(1, 2),
        read_k_0.transpose(1, 2),
        read_v_0.transpose(1, 2),
    )
    kv_cache.append_current(k_0, v_0, frame_id=cache_frame_id)
    read_k_1, read_v_1 = kv_cache.read_with_current(k_1, v_1)
    x_1 = flash_attn_func(
        q_1.transpose(1, 2),
        read_k_1.transpose(1, 2),
        read_v_1.transpose(1, 2),
    )

    ray_0, image_0 = x_0.split(stream_frame_tokens, dim=1)
    ray_1, image_1 = x_1.split(stream_frame_tokens, dim=1)
    return rearrange(
        torch.cat((ray_0, ray_1, image_0, image_1), dim=1),
        "B L H D -> B L (H D)",
    )


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pe,
    attn_mask=None,
    block_mask=None,
    kv_cache=None,
    cache_mode: str | None = None,
    cache_frame_id: int | None = None,
) -> Tensor:
    """Self-attention with optional RoPE and optional explicit attention mask.

    When ``attn_mask`` is None (default) we use the fast, bidirectional
    flash-attention path exactly as before. When ``attn_mask`` is provided
    (a boolean [L, L] "allowed" mask or an additive float mask, as produced by
    omninwm.models.mmdit.causal.build_blockwise_causal_mask), we fall back to
    PyTorch SDPA, which supports arbitrary masks — flash_attn_func does not.
    This is the block-wise causal training path for AR-diffusion.
    """
    if pe is None:
        pass
    elif isinstance(pe, torch.Tensor):
        q, k = apply_rope(q, k, pe)
    else:
        cos, sin = pe
        from liger_kernel.ops.rope import LigerRopeFunction

        q, k = LigerRopeFunction.apply(q, k, cos, sin)
        # to compare with the original implementation
        # k = reverse_rearrange_tensor(k)

    if kv_cache is not None:
        if block_mask is not None or attn_mask is not None:
            raise ValueError("KV-cache inference does not support attn_mask/block_mask")
        if cache_mode == "read_append_first_of_two":
            return _attention_read_append_first_of_two(
                q,
                k,
                v,
                kv_cache=kv_cache,
                cache_frame_id=cache_frame_id,
            )
        if cache_mode == "read":
            k, v = kv_cache.read_with_current(k, v)
        elif cache_mode == "append":
            kv_cache.append_current(k, v, frame_id=cache_frame_id)
        elif cache_mode == "read_append":
            k, v = kv_cache.read_append_current(k, v, frame_id=cache_frame_id)
        else:
            raise ValueError(f"unknown cache_mode for KV cache: {cache_mode!r}")

    if block_mask is not None:
        if attn_mask is not None:
            raise ValueError("attention received both attn_mask and block_mask")
        q_len, kv_len = block_mask.seq_lengths
        if q.shape[2] != q_len or k.shape[2] != kv_len or v.shape[2] != kv_len:
            raise ValueError(
                "block_mask sequence lengths do not match q/k/v: "
                f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}, "
                f"block_mask.seq_lengths={block_mask.seq_lengths}"
            )
        if q.shape[-1] < 16:
            raise ValueError(
                "compiled flex_attention requires head_dim >= 16 in this environment; "
                f"got head_dim={q.shape[-1]}"
            )
        x = compiled_flex_attention(
            q,
            k,
            v,
            block_mask=block_mask,
            kernel_options=_flex_attention_kernel_options,
        )
        x = rearrange(x, "B H L D -> B L (H D)")
        return x

    if attn_mask is not None:
        # q, k, v are [B, H, L, D] here (heads-second). SDPA wants the same.
        if attn_mask.dtype == torch.bool:
            sdpa_mask = attn_mask  # True = keep
        else:
            sdpa_mask = attn_mask  # additive float (0 / -inf)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        x = rearrange(x, "B H L D -> B L (H D)")
        return x

    q = rearrange(q, "B H L D -> B L H D")
    k = rearrange(k, "B H L D -> B L H D")
    v = rearrange(v, "B H L D -> B L H D")
    x = flash_attn_func(q, k, v)
    x = rearrange(x, "B L H D -> B L (H D)")

    return x


def liger_rope(pos: Tensor, dim: int, theta: int) -> Tuple:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)  # (b, seq, dim//2)
    cos = out.cos()
    sin = out.sin()

    return (cos, sin)


def rope(pos: Tensor, dim: int, theta: int) -> Tuple:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


def rearrange_tensor(tensor):
    """
    Rearranges the last dimension (D) of the input tensor based on the specified mapping:
    2d -> d, 2d+1 -> D/2 + d.

    Args:
        tensor (torch.Tensor): Input tensor of shape [B, H, L, D], where D is even.

    Returns:
        torch.Tensor: Tensor with rearranged last dimension, same shape as input.
    """
    B, H, L, D = tensor.shape
    if D % 2 != 0:
        raise ValueError("The last dimension D must be even.")

    half_D = D // 2
    indices = torch.empty(D, dtype=torch.long, device=tensor.device)

    # Fill the indices based on the mapping rule
    indices[:half_D] = torch.arange(0, D, 2, device=tensor.device)
    indices[half_D:] = torch.arange(1, D, 2, device=tensor.device)

    # Rearrange the tensor based on the computed indices
    return tensor.index_select(dim=-1, index=indices)


def reverse_rearrange_tensor(tensor):
    """
    Restores the original order of the last dimension (D) of the input tensor based on the reverse mapping:
    d -> 2d, D/2 + d -> 2d + 1.

    Args:
        tensor (torch.Tensor): Input tensor of shape [B, H, L, D], where D is even.

    Returns:
        torch.Tensor: Tensor with restored original last dimension order, same shape as input.
    """
    B, H, L, D = tensor.shape
    if D % 2 != 0:
        raise ValueError("The last dimension D must be even.")

    half_D = D // 2
    reverse_indices = torch.empty(D, dtype=torch.long, device=tensor.device)

    # Fill the reverse indices to restore the original order
    reverse_indices[::2] = torch.arange(half_D, device=tensor.device)
    reverse_indices[1::2] = torch.arange(half_D, D, device=tensor.device)

    # Rearrange the tensor based on the reverse indices
    return tensor.index_select(dim=-1, index=reverse_indices)
