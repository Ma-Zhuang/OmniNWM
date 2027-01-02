from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class PairedAttentionWorkspace:
    """Reusable scratch for the steady-state clean/current attention pair."""

    q: Tensor | None = None
    k: Tensor | None = None
    v: Tensor | None = None

    def reserve(
        self,
        *,
        batch_size: int,
        num_heads: int,
        query_tokens: int,
        kv_tokens: int,
        head_dim: int,
        device,
        dtype,
    ) -> tuple[Tensor, Tensor, Tensor]:
        q_shape = (2 * batch_size, query_tokens, num_heads, head_dim)
        kv_shape = (2 * batch_size, kv_tokens, num_heads, head_dim)
        if (
            self.q is None
            or tuple(self.q.shape) != q_shape
            or self.q.device != device
            or self.q.dtype != dtype
        ):
            self.q = torch.empty(q_shape, device=device, dtype=dtype)
        if (
            self.k is None
            or self.v is None
            or tuple(self.k.shape) != kv_shape
            or tuple(self.v.shape) != kv_shape
            or self.k.device != device
            or self.v.device != device
            or self.k.dtype != dtype
            or self.v.dtype != dtype
        ):
            self.k = torch.empty(kv_shape, device=device, dtype=dtype)
            self.v = torch.empty(kv_shape, device=device, dtype=dtype)
        assert self.v is not None
        return self.q, self.k, self.v


def extract_single_temporal_frame_id(img_ids: Tensor, raymap_ids: Tensor) -> int:
    """Return the only temporal frame id in a KV-cache request.

    KV-cache inference is framewise. Allowing multiple current temporal ids
    would remove the causal mask inside the current chunk and leak future
    current-frame K/V.
    """
    if img_ids.dim() != 3 or raymap_ids.dim() != 3:
        raise ValueError(
            "KV cache expects img_ids/raymap_ids shaped [B,L,axes], "
            f"got img_ids={tuple(img_ids.shape)}, raymap_ids={tuple(raymap_ids.shape)}"
        )
    if img_ids.shape[-1] < 1 or raymap_ids.shape[-1] < 1:
        raise ValueError("KV cache ids must include a temporal axis")
    temporal_ids = torch.cat(
        [raymap_ids[..., 0].reshape(-1), img_ids[..., 0].reshape(-1)],
        dim=0,
    )
    if temporal_ids.numel() == 0:
        raise ValueError("KV cache request must contain at least one token")
    first = temporal_ids[0]
    if not torch.equal(temporal_ids, first.expand_as(temporal_ids)):
        unique_ids = torch.unique(temporal_ids.detach().cpu()).tolist()
        raise ValueError(
            f"KV cache request must contain exactly one current temporal frame id, got {unique_ids}"
        )
    frame_id_value = float(first.detach().cpu().item())
    frame_id = int(frame_id_value)
    if frame_id_value != frame_id:
        raise ValueError(f"KV cache temporal frame id must be integer-like, got {frame_id_value}")
    return frame_id


@dataclass
class AttentionKVCache:
    k: Tensor
    v: Tensor
    length: int = 0
    layout: str = "full_heads_full_seq"
    tokens_per_frame: int | None = None
    max_visible_frames: int | None = None
    clean_history_capacity_frames: int | None = None
    sink_frames: int = 0
    sink_length: int = 0
    global_start_frame: int = 0
    history_start_frame: int = 0
    global_end_frame: int = 0
    retain_full_history_for_checkpoint: bool = False
    batch_paired_attention: bool = False
    _paired_attention_workspace: PairedAttentionWorkspace | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    @classmethod
    def allocate(
        cls,
        *,
        batch_size: int,
        num_heads: int,
        max_tokens: int,
        head_dim: int,
        device,
        dtype,
    ) -> "AttentionKVCache":
        shape = (batch_size, num_heads, max_tokens, head_dim)
        return cls(
            k=torch.empty(shape, device=device, dtype=dtype),
            v=torch.empty(shape, device=device, dtype=dtype),
            length=0,
            layout="full_heads_full_seq",
        )

    @classmethod
    def allocate_sp_attention_layout(
        cls,
        *,
        batch_size: int,
        heads_after_all_to_all: int,
        max_tokens: int,
        head_dim: int,
        device,
        dtype,
    ) -> "AttentionKVCache":
        shape = (batch_size, heads_after_all_to_all, max_tokens, head_dim)
        return cls(
            k=torch.empty(shape, device=device, dtype=dtype),
            v=torch.empty(shape, device=device, dtype=dtype),
            length=0,
            layout="local_heads_full_seq",
        )

    @property
    def max_tokens(self) -> int:
        return int(self.k.shape[2])

    def reset(self) -> None:
        self.length = 0
        self.sink_length = 0
        self.global_start_frame = 0
        self.history_start_frame = self.sink_frames
        self.global_end_frame = 0

    def validate_layout(self, expected_layout: str) -> None:
        if self.layout != expected_layout:
            raise ValueError(f"KV cache layout mismatch: expected {expected_layout!r}, got {self.layout!r}")

    def _validate_current(self, k: Tensor, v: Tensor) -> int:
        if k.shape != v.shape:
            raise ValueError(f"k/v cache shape mismatch: k={tuple(k.shape)}, v={tuple(v.shape)}")
        if k.dim() != 4:
            raise ValueError(f"expected k/v shaped [B, H, L, D], got {tuple(k.shape)}")
        expected = (self.k.shape[0], self.k.shape[1], self.k.shape[3])
        actual = (k.shape[0], k.shape[1], k.shape[3])
        if actual != expected:
            raise ValueError(f"k/v cache shape mismatch: expected B/H/D={expected}, got {actual}")
        if k.device != self.k.device or v.device != self.v.device:
            raise ValueError(
                "k/v cache device mismatch: "
                f"cache=({self.k.device}, {self.v.device}), current=({k.device}, {v.device})"
            )
        if k.dtype != self.k.dtype or v.dtype != self.v.dtype:
            raise ValueError(
                "k/v cache dtype mismatch: "
                f"cache=({self.k.dtype}, {self.v.dtype}), current=({k.dtype}, {v.dtype})"
            )
        return int(k.shape[2])

    def _check_capacity(self, num_new_tokens: int) -> None:
        new_length = self.length + num_new_tokens
        if new_length > self.max_tokens:
            raise ValueError(
                f"KV append exceeds cache capacity: length={self.length}, "
                f"new={num_new_tokens}, max={self.max_tokens}"
            )

    @property
    def is_rolling(self) -> bool:
        return self.tokens_per_frame is not None

    def configure_rolling_window(
        self,
        *,
        tokens_per_frame: int,
        max_visible_frames: int,
        global_start_frame: int = 0,
        sink_frames: int = 0,
        retain_full_history_for_checkpoint: bool = False,
    ) -> None:
        if tokens_per_frame <= 0:
            raise ValueError(f"tokens_per_frame must be positive, got {tokens_per_frame}")
        if max_visible_frames < 2:
            raise ValueError(
                "max_visible_frames must include at least one clean frame and current frame, "
                f"got {max_visible_frames}"
            )
        clean_history_capacity_frames = max_visible_frames - 1
        if sink_frames < 0 or sink_frames > clean_history_capacity_frames:
            raise ValueError(
                "sink_frames must fit inside the clean-history capacity: "
                f"sink_frames={sink_frames}, capacity={clean_history_capacity_frames}"
            )
        if not isinstance(retain_full_history_for_checkpoint, bool):
            raise TypeError(
                "retain_full_history_for_checkpoint must be a boolean, "
                f"got {retain_full_history_for_checkpoint!r}"
            )
        if retain_full_history_for_checkpoint and self.max_tokens % tokens_per_frame != 0:
            raise ValueError(
                "checkpoint-safe rolling KV backing must contain whole frames: "
                f"max_tokens={self.max_tokens}, tokens_per_frame={tokens_per_frame}"
            )
        required_tokens = clean_history_capacity_frames * tokens_per_frame
        if required_tokens > self.max_tokens:
            raise ValueError(
                "rolling KV cache storage is smaller than requested window: "
                f"required={required_tokens}, max_tokens={self.max_tokens}"
            )
        self.tokens_per_frame = int(tokens_per_frame)
        self.max_visible_frames = int(max_visible_frames)
        self.clean_history_capacity_frames = int(clean_history_capacity_frames)
        self.sink_frames = int(sink_frames)
        self.sink_length = 0
        self.global_start_frame = int(global_start_frame)
        self.history_start_frame = int(global_start_frame) + int(sink_frames)
        self.global_end_frame = int(global_start_frame)
        self.retain_full_history_for_checkpoint = retain_full_history_for_checkpoint
        self.length = 0

    def _validate_rolling_current(self, num_new_tokens: int, frame_id: int | None) -> int:
        if not self.is_rolling:
            return num_new_tokens
        if frame_id is None:
            raise ValueError("rolling KV cache append requires frame_id")
        if self.tokens_per_frame is None or self.clean_history_capacity_frames is None:
            raise ValueError("rolling KV cache is not fully configured")
        if num_new_tokens != self.tokens_per_frame:
            raise ValueError(
                "rolling KV cache append must contain exactly one frame: "
                f"tokens={num_new_tokens}, tokens_per_frame={self.tokens_per_frame}"
            )
        if frame_id != self.global_end_frame:
            raise ValueError(
                "rolling KV cache frame-id mismatch: "
                f"frame_id={frame_id}, expected_frame_id={self.global_end_frame}, "
                f"range=[{self.global_start_frame},{self.global_end_frame})"
            )
        return num_new_tokens

    def _append_rolling_current(self, k: Tensor, v: Tensor, frame_id: int | None) -> None:
        num_new_tokens = self._validate_current(k, v)
        self._validate_rolling_current(num_new_tokens, frame_id)
        assert self.tokens_per_frame is not None
        assert self.clean_history_capacity_frames is not None

        if self.retain_full_history_for_checkpoint:
            self._check_capacity(self.tokens_per_frame)
            start = self.length
            end = start + self.tokens_per_frame
            self.k[:, :, start:end].copy_(k.detach())
            self.v[:, :, start:end].copy_(v.detach())

            sink_capacity_tokens = self.sink_frames * self.tokens_per_frame
            if self.sink_length < sink_capacity_tokens:
                self.sink_length = end
            self.length = end
            self.global_end_frame = frame_id + 1

            history_capacity_frames = self.clean_history_capacity_frames - self.sink_frames
            stored_history_frames = (self.length - self.sink_length) // self.tokens_per_frame
            self.history_start_frame = self.global_end_frame - min(
                stored_history_frames,
                history_capacity_frames,
            )
            if self.sink_frames == 0:
                self.global_start_frame = self.history_start_frame
            return

        sink_capacity_tokens = self.sink_frames * self.tokens_per_frame
        if self.sink_length < sink_capacity_tokens:
            start = self.sink_length
            end = start + self.tokens_per_frame
            self.k[:, :, start:end].copy_(k.detach())
            self.v[:, :, start:end].copy_(v.detach())
            self.sink_length = end
            self.length = end
            self.global_end_frame = frame_id + 1
            return

        history_capacity_tokens = (
            self.clean_history_capacity_frames - self.sink_frames
        ) * self.tokens_per_frame
        if history_capacity_tokens == 0:
            self.length = self.sink_length
            self.history_start_frame = frame_id + 1
            self.global_end_frame = frame_id + 1
            return

        history_length = self.length - self.sink_length
        if history_length == history_capacity_tokens:
            keep_tokens = history_capacity_tokens - self.tokens_per_frame
            if keep_tokens > 0:
                history_start = self.sink_length
                # Frame-sized source/destination slices do not overlap. Moving
                # them left in order avoids a full-history temporary tensor.
                for offset in range(0, keep_tokens, self.tokens_per_frame):
                    dst_start = history_start + offset
                    src_start = dst_start + self.tokens_per_frame
                    dst_end = dst_start + self.tokens_per_frame
                    src_end = src_start + self.tokens_per_frame
                    self.k[:, :, dst_start:dst_end].copy_(self.k[:, :, src_start:src_end])
                    self.v[:, :, dst_start:dst_end].copy_(self.v[:, :, src_start:src_end])
            start = self.sink_length + keep_tokens
            self.history_start_frame += 1
            if self.sink_frames == 0:
                self.global_start_frame = self.history_start_frame
        else:
            start = self.length
        end = start + self.tokens_per_frame
        self.k[:, :, start:end].copy_(k.detach())
        self.v[:, :, start:end].copy_(v.detach())
        self.length = end
        self.global_end_frame = frame_id + 1

    def read_with_current(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        num_new_tokens = self._validate_current(k, v)
        if self.is_rolling and num_new_tokens != self.tokens_per_frame:
            raise ValueError(
                "rolling KV cache read must contain exactly one frame: "
                f"tokens={num_new_tokens}, tokens_per_frame={self.tokens_per_frame}"
            )
        if self.length == 0:
            return k, v
        if self.retain_full_history_for_checkpoint:
            assert self.tokens_per_frame is not None
            assert self.clean_history_capacity_frames is not None
            history_capacity_tokens = (
                self.clean_history_capacity_frames - self.sink_frames
            ) * self.tokens_per_frame
            recent_start = max(
                self.sink_length,
                self.length - history_capacity_tokens,
            )
            k_parts = []
            v_parts = []
            if self.sink_length > 0:
                k_parts.append(self.k[:, :, : self.sink_length])
                v_parts.append(self.v[:, :, : self.sink_length])
            if recent_start < self.length:
                k_parts.append(self.k[:, :, recent_start : self.length])
                v_parts.append(self.v[:, :, recent_start : self.length])
            k_parts.append(k)
            v_parts.append(v)
            return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)
        return (
            torch.cat([self.k[:, :, : self.length], k], dim=2),
            torch.cat([self.v[:, :, : self.length], v], dim=2),
        )

    def append_current(self, k: Tensor, v: Tensor, *, frame_id: int | None = None) -> None:
        if self.is_rolling:
            self._append_rolling_current(k, v, frame_id)
            return
        num_new_tokens = self._validate_current(k, v)
        self._validate_rolling_current(num_new_tokens, frame_id)
        self._check_capacity(num_new_tokens)
        start = self.length
        end = start + num_new_tokens
        self.k[:, :, start:end].copy_(k.detach())
        self.v[:, :, start:end].copy_(v.detach())
        self.length = end

    def read_append_current(
        self,
        k: Tensor,
        v: Tensor,
        *,
        frame_id: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        if self.is_rolling:
            if self.retain_full_history_for_checkpoint:
                read_k, read_v = self.read_with_current(k, v)
            elif self.length == 0:
                read_k, read_v = k, v
            else:
                read_k = torch.cat([self.k[:, :, : self.length], k], dim=2)
                read_v = torch.cat([self.v[:, :, : self.length], v], dim=2)
            self._append_rolling_current(k, v, frame_id)
            return read_k, read_v
        num_new_tokens = self._validate_current(k, v)
        self._validate_rolling_current(num_new_tokens, frame_id)
        self._check_capacity(num_new_tokens)
        start = self.length
        end = start + num_new_tokens
        self.k[:, :, start:end].copy_(k.detach())
        self.v[:, :, start:end].copy_(v.detach())
        self.length = end
        return self.k[:, :, :end], self.v[:, :, :end]


@dataclass
class LayerKVCache:
    combined: AttentionKVCache | None = None
    single: AttentionKVCache | None = None


class _MMDiTKVCacheStorageRestoreHandle:
    def __init__(
        self,
        cache: "MMDiTKVCache",
        original_devices: list[tuple[torch.device, torch.device]],
    ):
        self._cache = cache
        self._original_devices = original_devices
        self._restored = False

    def restore(self) -> None:
        if self._restored:
            return
        if not self._cache.storage_is_parked:
            raise RuntimeError("cannot restore KV-cache storage that is not parked")

        caches = self._cache._attention_caches()
        if len(caches) != len(self._original_devices):
            raise RuntimeError(
                "KV-cache structure changed while storage was parked: "
                f"caches={len(caches)}, expected={len(self._original_devices)}"
            )

        restored: list[tuple[Tensor, Tensor]] = []
        for layer_cache, (k_device, v_device) in zip(
            caches,
            self._original_devices,
            strict=True,
        ):
            restored.append(
                (
                    layer_cache.k.to(
                        device=k_device,
                        non_blocking=layer_cache.k.is_pinned(),
                    ),
                    layer_cache.v.to(
                        device=v_device,
                        non_blocking=layer_cache.v.is_pinned(),
                    ),
                )
            )
        for layer_cache, (k, v) in zip(caches, restored, strict=True):
            layer_cache.k = k
            layer_cache.v = v

        self._cache._storage_is_parked = False
        self._restored = True


@dataclass
class MMDiTKVCache:
    double: list[LayerKVCache]
    single: list[LayerKVCache]
    appended_frame_ids: list[int] = field(default_factory=list)
    base_frame_id: int = 0
    batch_paired_attention: bool = False
    _storage_is_parked: bool = field(default=False, init=False, repr=False, compare=False)

    @classmethod
    def init(
        cls,
        *,
        num_double_blocks: int,
        num_single_blocks: int,
        batch_size: int,
        num_heads: int,
        max_tokens: int,
        head_dim: int,
        device,
        dtype,
    ) -> "MMDiTKVCache":
        def make_attention_cache() -> AttentionKVCache:
            return AttentionKVCache.allocate(
                batch_size=batch_size,
                num_heads=num_heads,
                max_tokens=max_tokens,
                head_dim=head_dim,
                device=device,
                dtype=dtype,
            )

        return cls(
            double=[LayerKVCache(combined=make_attention_cache()) for _ in range(num_double_blocks)],
            single=[LayerKVCache(single=make_attention_cache()) for _ in range(num_single_blocks)],
        )

    @classmethod
    def init_sp_attention_layout(
        cls,
        *,
        num_double_blocks: int,
        num_single_blocks: int,
        batch_size: int,
        heads_after_all_to_all: int,
        max_tokens: int,
        head_dim: int,
        device,
        dtype,
    ) -> "MMDiTKVCache":
        def make_attention_cache() -> AttentionKVCache:
            return AttentionKVCache.allocate_sp_attention_layout(
                batch_size=batch_size,
                heads_after_all_to_all=heads_after_all_to_all,
                max_tokens=max_tokens,
                head_dim=head_dim,
                device=device,
                dtype=dtype,
            )

        return cls(
            double=[LayerKVCache(combined=make_attention_cache()) for _ in range(num_double_blocks)],
            single=[LayerKVCache(single=make_attention_cache()) for _ in range(num_single_blocks)],
        )

    def reset(self) -> None:
        for layer in [*self.double, *self.single]:
            for cache in (layer.combined, layer.single):
                if cache is not None:
                    cache.reset()
        self.appended_frame_ids.clear()
        self.base_frame_id = 0

    def _attention_caches(self) -> list[AttentionKVCache]:
        caches = []
        for layer in [*self.double, *self.single]:
            for cache in (layer.combined, layer.single):
                if cache is not None:
                    caches.append(cache)
        return caches

    @property
    def storage_is_parked(self) -> bool:
        return self._storage_is_parked

    def park_storage_to_cpu(
        self,
        *,
        pin_memory: bool = False,
    ) -> _MMDiTKVCacheStorageRestoreHandle:
        """Move all K/V storage to CPU and return an idempotent restore handle.

        Cache lengths, layouts, frame ids, and rolling-window metadata are kept
        on their existing container objects. Copies finish before GPU storage
        references are released, so score forwards cannot race the offload.
        """
        if self._storage_is_parked:
            raise RuntimeError("KV-cache storage is already parked on CPU")

        caches = self._attention_caches()
        original_devices = [(cache.k.device, cache.v.device) for cache in caches]
        parked: list[tuple[Tensor, Tensor]] = []
        for cache in caches:
            if cache.k.device.type == "cpu":
                parked_k = cache.k
            elif pin_memory:
                parked_k = torch.empty_like(cache.k, device="cpu", pin_memory=True)
                parked_k.copy_(cache.k, non_blocking=False)
            else:
                parked_k = cache.k.to(device="cpu", non_blocking=False)

            if cache.v.device.type == "cpu":
                parked_v = cache.v
            elif pin_memory:
                parked_v = torch.empty_like(cache.v, device="cpu", pin_memory=True)
                parked_v.copy_(cache.v, non_blocking=False)
            else:
                parked_v = cache.v.to(device="cpu", non_blocking=False)
            parked.append((parked_k, parked_v))

        for cache, (k, v) in zip(caches, parked, strict=True):
            cache.k = k
            cache.v = v
        self._storage_is_parked = True
        return _MMDiTKVCacheStorageRestoreHandle(self, original_devices)

    def configure_rolling_window(
        self,
        *,
        tokens_per_frame: int,
        max_visible_frames: int,
        global_start_frame: int = 0,
        sink_frames: int = 0,
        retain_full_history_for_checkpoint: bool = False,
    ) -> None:
        if retain_full_history_for_checkpoint and self.batch_paired_attention:
            raise ValueError(
                "checkpoint-safe rolling KV backing is training-only and cannot be "
                "combined with batch_paired_attention"
            )
        paired_attention_workspace = PairedAttentionWorkspace() if self.batch_paired_attention else None
        for cache in self._attention_caches():
            cache.configure_rolling_window(
                tokens_per_frame=tokens_per_frame,
                max_visible_frames=max_visible_frames,
                global_start_frame=global_start_frame,
                sink_frames=sink_frames,
                retain_full_history_for_checkpoint=retain_full_history_for_checkpoint,
            )
            cache.batch_paired_attention = self.batch_paired_attention
            cache._paired_attention_workspace = paired_attention_workspace
        self.appended_frame_ids.clear()
        self.base_frame_id = int(global_start_frame)

    def enable_batch_paired_attention(self) -> None:
        """Use one batch-2 kernel for a full rolling clean/current pair."""

        caches = self._attention_caches()
        if any(cache.retain_full_history_for_checkpoint for cache in caches):
            raise ValueError(
                "checkpoint-safe rolling KV backing cannot be combined with batch_paired_attention"
            )
        self.batch_paired_attention = True
        paired_attention_workspace = PairedAttentionWorkspace()
        for cache in caches:
            cache.batch_paired_attention = True
            cache._paired_attention_workspace = paired_attention_workspace

    def configure_frame_offset(self, global_start_frame: int) -> None:
        if self.is_rolling:
            raise ValueError("configure_frame_offset is only valid for full-history KV cache")
        self.base_frame_id = int(global_start_frame)
        self.appended_frame_ids.clear()

    @property
    def is_rolling(self) -> bool:
        return any(cache.is_rolling for cache in self._attention_caches())

    def _rolling_layer_ranges(self) -> set[tuple[int, int, int, int, int, int]]:
        return {
            (
                cache.global_start_frame,
                cache.history_start_frame,
                cache.global_end_frame,
                cache.sink_frames,
                cache.sink_length,
                cache.length,
            )
            for cache in self._attention_caches()
        }

    def snapshot_state(self):
        caches = self._attention_caches()
        if self.is_rolling:
            return {
                "rolling": True,
                "appended_frame_ids": list(self.appended_frame_ids),
                "caches": [
                    {
                        "length": cache.length,
                        "sink_length": cache.sink_length,
                        "global_start_frame": cache.global_start_frame,
                        "history_start_frame": cache.history_start_frame,
                        "global_end_frame": cache.global_end_frame,
                        **(
                            {}
                            if cache.retain_full_history_for_checkpoint
                            else {
                                "k": cache.k[:, :, : cache.length].clone(),
                                "v": cache.v[:, :, : cache.length].clone(),
                            }
                        ),
                    }
                    for cache in caches
                ],
            }
        return (
            [cache.length for cache in caches],
            list(self.appended_frame_ids),
            self.base_frame_id,
        )

    def restore_state(self, snapshot) -> None:
        if isinstance(snapshot, dict):
            cache_snapshots = snapshot["caches"]
            caches = self._attention_caches()
            if len(cache_snapshots) != len(caches):
                raise ValueError(
                    "KV cache snapshot does not match cache structure: "
                    f"snapshot={len(cache_snapshots)}, caches={len(caches)}"
                )
            for cache, cache_snapshot in zip(caches, cache_snapshots):
                length = int(cache_snapshot["length"])
                cache.length = length
                cache.sink_length = int(cache_snapshot["sink_length"])
                cache.global_start_frame = int(cache_snapshot["global_start_frame"])
                cache.history_start_frame = int(cache_snapshot["history_start_frame"])
                cache.global_end_frame = int(cache_snapshot["global_end_frame"])
                if length > 0 and "k" in cache_snapshot:
                    cache.k[:, :, :length].copy_(cache_snapshot["k"])
                    cache.v[:, :, :length].copy_(cache_snapshot["v"])
            self.appended_frame_ids = list(snapshot["appended_frame_ids"])
            return

        if len(snapshot) == 2:
            lengths, appended_frame_ids = snapshot
            base_frame_id = self.base_frame_id
        else:
            lengths, appended_frame_ids, base_frame_id = snapshot
        caches = self._attention_caches()
        if len(lengths) != len(caches):
            raise ValueError(
                "KV cache snapshot does not match cache structure: "
                f"snapshot={len(lengths)}, caches={len(caches)}"
            )
        for cache, length in zip(caches, lengths):
            cache.length = length
        self.appended_frame_ids = list(appended_frame_ids)
        self.base_frame_id = int(base_frame_id)

    @property
    def next_frame_id(self) -> int:
        if self.is_rolling:
            ranges = self._rolling_layer_ranges()
            if len(ranges) != 1:
                raise ValueError(f"rolling KV cache layer ranges diverged: {sorted(ranges)}")
            return next(iter(ranges))[2]
        return self.base_frame_id + len(self.appended_frame_ids)

    def validate_frame_request(self, frame_id: int, cache_mode: str | None) -> None:
        if cache_mode not in {
            "read",
            "append",
            "read_append",
            "read_append_first_of_two",
        }:
            raise ValueError(f"unknown cache_mode for KV cache: {cache_mode!r}")
        expected = self.next_frame_id
        if frame_id != expected:
            raise ValueError(
                "KV cache frame-id mismatch: "
                f"mode={cache_mode!r}, frame_id={frame_id}, expected_next={expected}, "
                f"appended={self.appended_frame_ids}"
            )

    def commit_frame_request(self, frame_id: int, cache_mode: str | None) -> None:
        if cache_mode in {
            "append",
            "read_append",
            "read_append_first_of_two",
        }:
            if self.is_rolling:
                ranges = self._rolling_layer_ranges()
                expected_range = next(iter(ranges)) if len(ranges) == 1 else None
                if len(ranges) != 1 or expected_range[2] != frame_id + 1:
                    raise ValueError(
                        "rolling KV cache append did not update all layers consistently: "
                        f"frame_id={frame_id}, ranges={sorted(ranges)}"
                    )
            else:
                lengths = {cache.length for cache in self._attention_caches()}
                if len(lengths) != 1:
                    raise ValueError(
                        "full-history KV cache append did not update all layers consistently: "
                        f"frame_id={frame_id}, lengths={sorted(lengths)}"
                    )
                self.appended_frame_ids.append(frame_id)
