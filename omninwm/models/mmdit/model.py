# Modified from Flux
#
# Copyright 2024 Black Forest Labs

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.distributed as dist
from einops import rearrange
from torch import Tensor, nn

from omninwm.models.mmdit.causal import (
    build_blockwise_causal_mask,
    build_teacher_forcing_causal_mask,
)
from omninwm.models.mmdit.flex_blockmask import (
    build_flex_block_mask,
    build_normal_token_layout,
    build_teacher_forcing_token_layout,
)
from omninwm.models.mmdit.kv_cache import MMDiTKVCache, extract_single_temporal_frame_id
from omninwm.models.mmdit.layers import (
    DoubleStreamBlock,
    EmbedND,
    LastLayer,
    LigerEmbedND,
    MLPEmbedder,
    ModulationOut,
    SingleStreamBlock,
    pack,
    timestep_embedding,
)
from omninwm.utils.ckpt import load_checkpoint


@dataclass
class MMDiTConfig:
    model_type = "MMDiT"
    from_pretrained: str
    cache_dir: str
    in_channels: int
    hidden_size: int
    mlp_ratio: float
    num_heads: int
    depth: int
    depth_single_blocks: int
    axes_dim: list[int]
    cross_view_list: list[int]
    theta: int
    qkv_bias: bool
    fused_qkv: bool = True
    grad_ckpt_settings: tuple[int, int] | None = None
    use_liger_rope: bool = False
    patch_size: int = 2
    mv_order_map: dict = None
    use_depth: bool = False
    use_seg: bool = False
    use_multi_level_noise: bool = False
    # === Causal / AR-diffusion options (Causal Forcing++) ===
    # When is_causal is True, the MMDiT uses block-wise causal attention along the
    # temporal axis (see omninwm/models/mmdit/causal.py). num_frame_per_block=1
    # gives a frame-wise AR model; >1 gives a chunk-wise AR model.
    is_causal: bool = False
    num_frame_per_block: int = 1
    ar_teacher_forcing_mode: str | None = None
    causal_attention_impl: str = "sdpa_dense"
    # Optional SolarWM-style AnyFlow forward-map conditioning. Keeping the
    # default as flow matching preserves the original module/state contract.
    flow_objective: str = "flow_matching"
    anyflow_gate: float = 0.25

    def get(self, attribute_name, default=None):
        return getattr(self, attribute_name, default)

    def __contains__(self, attribute_name):
        return hasattr(self, attribute_name)


class MMDiTModel(nn.Module):
    config_class = MMDiTConfig

    def __init__(self, config: MMDiTConfig):
        super().__init__()

        self.config = config
        self.in_channels = config.in_channels
        self.out_channels = self.in_channels
        self.patch_size = config.patch_size
        self.mv_order_map = config.mv_order_map
        self.cross_view_list = config.cross_view_list
        self.use_depth = config.use_depth
        self.use_seg = config.use_seg
        self.use_multi_level_noise = config.use_multi_level_noise
        self.is_causal = config.get("is_causal", False)
        self.num_frame_per_block = config.get("num_frame_per_block", 1)
        self.ar_teacher_forcing_mode = config.get("ar_teacher_forcing_mode", None)
        self.causal_attention_impl = config.get("causal_attention_impl", "sdpa_dense")
        self.flow_objective = config.get("flow_objective", "flow_matching")
        self.anyflow_gate = float(config.get("anyflow_gate", 0.25))
        if self.flow_objective not in {"flow_matching", "anyflow_forward_map"}:
            raise ValueError(f"Unknown flow_objective: {self.flow_objective!r}")
        if not 0.0 <= self.anyflow_gate <= 1.0:
            raise ValueError(f"anyflow_gate must be in [0,1], got {self.anyflow_gate}")
        if self.causal_attention_impl not in {"sdpa_dense", "flex_blockmask"}:
            raise ValueError(
                "causal_attention_impl must be 'sdpa_dense' or 'flex_blockmask', "
                f"got {self.causal_attention_impl!r}"
            )
        if self.causal_attention_impl == "flex_blockmask" and not self.is_causal:
            raise ValueError("causal_attention_impl='flex_blockmask' requires is_causal=True")
        if self.causal_attention_impl == "flex_blockmask" and self.mv_order_map is not None:
            raise NotImplementedError(
                "causal_attention_impl='flex_blockmask' is currently supported only for "
                "single-view/no cross-view attention configs"
            )
        self._flex_block_mask_cache = {}

        if config.hidden_size % config.num_heads != 0:
            raise ValueError(
                f"Hidden size {config.hidden_size} must be divisible by num_heads {config.num_heads}"
            )

        pe_dim = config.hidden_size // config.num_heads
        if sum(config.axes_dim) != pe_dim:
            raise ValueError(f"Got {config.axes_dim} but expected positional dim {pe_dim}")

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        pe_embedder_cls = LigerEmbedND if config.use_liger_rope else EmbedND
        self.pe_embedder = pe_embedder_cls(dim=pe_dim, theta=config.theta, axes_dim=config.axes_dim)

        self.img_in = nn.Linear(self.in_channels, self.hidden_size, bias=True)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
        if self.uses_anyflow:
            self.r_time_in = deepcopy(self.time_in)

        if self.use_depth and self.use_seg:
            cond_channels = self.in_channels // 3
        elif self.use_depth or self.use_seg:
            cond_channels = self.in_channels // 2
        else:
            cond_channels = self.in_channels

        cond_input_dim = cond_channels + self.patch_size**2

        self.cond_in = nn.Linear(cond_input_dim, self.hidden_size, bias=True)

        self.double_blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    qkv_bias=config.qkv_bias,
                    fused_qkv=config.fused_qkv,
                    use_multi_level_noise=self.use_multi_level_noise,
                )
                for _ in range(config.depth)
            ]
        )
        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    fused_qkv=config.fused_qkv,
                    mv_order_map=self.mv_order_map if layer_idx in self.cross_view_list else None,
                    use_multi_level_noise=self.use_multi_level_noise,
                )
                for layer_idx in range(config.depth_single_blocks)
            ]
        )
        self.final_layer = LastLayer(
            self.hidden_size, 1, self.out_channels, use_multi_level_noise=self.use_multi_level_noise
        )

        self.traj_cond_in = nn.Linear(24, self.hidden_size, bias=True)
        self.initialize_weights()

        if self.config.grad_ckpt_settings:
            self.forward = self.forward_selective_ckpt
        else:
            self.forward = self.forward_ckpt
        self._input_requires_grad = False

    def initialize_weights(self):
        nn.init.zeros_(self.cond_in.weight)
        nn.init.zeros_(self.cond_in.bias)

    @property
    def uses_anyflow(self) -> bool:
        return self.flow_objective == "anyflow_forward_map"

    def initialize_anyflow_r_time_from_time(self) -> bool:
        """Reset the objective-only endpoint MLP from the loaded time MLP."""

        if not self.uses_anyflow:
            return False
        self.r_time_in.load_state_dict(self.time_in.state_dict(), strict=True)
        return True

    def _embed_with_time_module(
        self,
        timesteps: Tensor,
        module: nn.Module,
        *,
        per_frame: bool = False,
    ) -> Tensor:
        def embed(times: Tensor) -> Tensor:
            if self.uses_anyflow:
                # AnyFlow differentiates nearby normalized times. Compute the
                # phase (including the factor of 1000) in FP32 before casting
                # the finished embedding to the MLP's activation dtype.
                embedding = timestep_embedding(times.float(), 256)
                return module(embedding.to(dtype=module.in_layer.weight.dtype))
            return module(timestep_embedding(times, 256))

        if self.use_multi_level_noise:
            if timesteps.dim() != 2:
                raise ValueError(
                    "use_multi_level_noise=True requires timesteps shaped [B,T]; "
                    f"got {tuple(timesteps.shape)}"
                )
            batch_size, num_frames = timesteps.shape
            if per_frame and num_frames > 1:
                return torch.stack(
                    [embed(timesteps[:, t].contiguous()) for t in range(num_frames)],
                    dim=1,
                )
            flattened = rearrange(timesteps, "b t -> (b t)")
            embedded = embed(flattened)
            return rearrange(
                embedded,
                "(b t) c -> b t c",
                b=batch_size,
                t=num_frames,
            )
        return embed(timesteps)

    def _embed_timesteps(self, timesteps: Tensor, *, per_frame: bool = False) -> Tensor:
        return self._embed_with_time_module(timesteps, self.time_in, per_frame=per_frame)

    def _embed_r_timesteps(self, r_timesteps: Tensor, *, per_frame: bool = False) -> Tensor:
        if not self.uses_anyflow:
            raise ValueError("r timestep embedding is available only for AnyFlow models")
        return self._embed_with_time_module(r_timesteps, self.r_time_in, per_frame=per_frame)

    def _time_condition(
        self,
        timesteps: Tensor,
        r_timesteps: Tensor | None = None,
        *,
        per_frame: bool = False,
    ) -> Tensor:
        time_vec = self._embed_timesteps(timesteps, per_frame=per_frame)
        if not self.uses_anyflow:
            if r_timesteps is not None:
                raise ValueError("flow-matching model does not accept r_timesteps")
            return time_vec
        if r_timesteps is None:
            raise ValueError("AnyFlow model forward requires r_timesteps")
        if r_timesteps.shape != timesteps.shape:
            raise ValueError(
                "r_timesteps shape must match timesteps: "
                f"{tuple(r_timesteps.shape)} != {tuple(timesteps.shape)}"
            )
        r_vec = self._embed_r_timesteps(
            r_timesteps.to(device=timesteps.device, dtype=torch.float32),
            per_frame=per_frame,
        )
        return (1.0 - self.anyflow_gate) * time_vec + self.anyflow_gate * r_vec

    def prepare_block_inputs(
        self,
        img: Tensor,
        img_ids: Tensor,
        raymap: Tensor,
        raymap_ids: Tensor,
        timesteps: Tensor,
        cond: Tensor = None,
        r_timesteps: Tensor | None = None,
        *,
        inference_invariant_cache: dict | None = None,
        frame_id: int | None = None,
        timestep_cache_key: int | float | tuple | None = None,
        per_frame_time_projection: bool = False,
    ):
        """
        obtain the processed:
            img: projected noisy img latent,
            raymap: ego traj,
            pe: the positional embeddings for concatenated img and traj
        """
        if inference_invariant_cache is not None and torch.is_grad_enabled():
            raise ValueError(
                "inference_invariant_cache is inference-only and cannot be used while gradients are enabled"
            )
        if inference_invariant_cache is not None and self.uses_anyflow:
            if (
                r_timesteps is None
                or not isinstance(timestep_cache_key, tuple)
                or len(timestep_cache_key) != 3
                or timestep_cache_key[0] != "anyflow"
            ):
                raise ValueError(
                    "AnyFlow invariant time cache requires r_timesteps and a "
                    "structured ('anyflow', t_key, r_key) timestep_cache_key"
                )
        if inference_invariant_cache is not None:
            if frame_id is None:
                raise ValueError("frame_id is required with inference_invariant_cache")
            if timestep_cache_key is None:
                raise ValueError("timestep_cache_key is required with inference_invariant_cache")

        # The noisy image projection changes at every denoising evaluation.
        img = self.img_in(img)

        frame_inputs = None
        if inference_invariant_cache is not None:
            frame_cache_key = (
                int(frame_id)
                if timesteps.dim() != 2 or timesteps.shape[1] == 1
                else (int(frame_id), int(timesteps.shape[1]))
            )
            frame_inputs = inference_invariant_cache.setdefault("frame_inputs", {})
            frame_inputs = frame_inputs.get(frame_cache_key)
        if frame_inputs is None:
            cond_projection = self.cond_in(cond)
            packed_raymap = pack(raymap, self.patch_size)
            raymap_projection = self.traj_cond_in(packed_raymap)
            ids = torch.cat((raymap_ids, img_ids), dim=1)
            pe = self.pe_embedder(ids)
            frame_inputs = (cond_projection, raymap_projection, pe)
            if inference_invariant_cache is not None:
                inference_invariant_cache["frame_inputs"][frame_cache_key] = frame_inputs

        cond_projection, raymap, pe = frame_inputs
        img = img + cond_projection

        vec = None
        if inference_invariant_cache is not None:
            vec = inference_invariant_cache.setdefault("time_vectors", {}).get(timestep_cache_key)
        if vec is None:
            vec = self._time_condition(
                timesteps,
                r_timesteps,
                per_frame=per_frame_time_projection,
            )
            if inference_invariant_cache is not None:
                inference_invariant_cache["time_vectors"][timestep_cache_key] = vec

        if self._input_requires_grad:
            # we only apply lora to double/single blocks, thus we only need to enable grad for these inputs
            img.requires_grad_()
            raymap.requires_grad_()

        return img, raymap, vec, pe

    def prepare_inference_modulations(
        self,
        vec: Tensor,
        *,
        inference_invariant_cache: dict,
        timestep_cache_key: int | float | tuple,
        per_frame: bool = False,
    ):
        """Cache block modulation outputs for one no-grad inference rollout."""
        if torch.is_grad_enabled():
            raise ValueError(
                "inference_invariant_cache is inference-only and cannot be used while gradients are enabled"
            )
        cached = inference_invariant_cache.setdefault("modulations", {}).get(timestep_cache_key)
        if cached is not None:
            return cached

        def cache_scale_factor(modulation: ModulationOut | None):
            if modulation is None:
                return None
            return ModulationOut(
                shift=modulation.shift,
                scale=modulation.scale,
                gate=modulation.gate,
                scale_factor=1 + modulation.scale,
            )

        def cache_pair(modulations):
            first, second = modulations
            return cache_scale_factor(first), cache_scale_factor(second)

        cached = {
            "double": tuple(
                (
                    cache_pair(block.img_mod(vec, per_frame=per_frame)),
                    cache_pair(block.txt_mod(vec, per_frame=per_frame)),
                )
                for block in self.double_blocks
            ),
            "single": tuple(
                cache_scale_factor(block.modulation(vec, per_frame=per_frame)[0])
                for block in self.single_blocks
            ),
            "final": self.final_layer.compute_modulation(vec, per_frame=per_frame),
        }
        inference_invariant_cache["modulations"][timestep_cache_key] = cached
        return cached

    def fuse_qkv_projections_for_inference(self) -> None:
        """Materialize the existing Q/K/V projections as one inference GEMM."""

        if self.training:
            raise ValueError("fuse_qkv_projections_for_inference requires model.eval()")

        def fuse_linears(linears: tuple[nn.Linear, ...]) -> nn.Linear:
            if not all(isinstance(linear, nn.Linear) for linear in linears):
                raise TypeError("inference QKV fusion requires unsharded nn.Linear projections")
            input_sizes = {linear.in_features for linear in linears}
            bias_modes = {linear.bias is not None for linear in linears}
            weight_grad_modes = {linear.weight.requires_grad for linear in linears}
            bias_grad_modes = {linear.bias.requires_grad for linear in linears if linear.bias is not None}
            if (
                len(input_sizes) != 1
                or len(bias_modes) != 1
                or len(weight_grad_modes) != 1
                or len(bias_grad_modes) > 1
            ):
                raise ValueError("QKV projections must share input width, bias mode, and gradient state")

            first = linears[0]
            fused = nn.Linear(
                first.in_features,
                sum(linear.out_features for linear in linears),
                bias=first.bias is not None,
                device=first.weight.device,
                dtype=first.weight.dtype,
            )
            offset = 0
            with torch.no_grad():
                for linear in linears:
                    end = offset + linear.out_features
                    fused.weight[offset:end].copy_(linear.weight)
                    if fused.bias is not None:
                        fused.bias[offset:end].copy_(linear.bias)
                    offset = end
            fused.weight.requires_grad_(weight_grad_modes.pop())
            if fused.bias is not None:
                fused.bias.requires_grad_(bias_grad_modes.pop())
            fused.train(first.training)
            return fused

        for block in self.double_blocks:
            for stream_name in ("img_attn", "txt_attn"):
                attn = getattr(block, stream_name)
                if attn.fused_qkv:
                    continue
                attn.qkv = fuse_linears((attn.q_proj, attn.k_proj, attn.v_proj))
                del attn.q_proj, attn.k_proj, attn.v_proj
                attn.fused_qkv = True

        for block in self.single_blocks:
            if block.fused_qkv:
                continue
            block.linear1 = fuse_linears((block.q_proj, block.k_proj, block.v_mlp))
            del block.q_proj, block.k_proj, block.v_mlp
            block.fused_qkv = True

        self.config.fused_qkv = True

    def enable_input_require_grads(self):
        """Fit peft lora. This method should not be called manually."""
        self._input_requires_grad = True

    def _build_causal_mask(self, img_ids: Tensor, img_len: int, device, dtype):
        """Build the block-wise causal attention mask for the current sequence.

        The attention sequence inside every block is [raymap_tokens, img_tokens],
        each of length img_len = T * frame_seqlen, so num_streams=2. We recover T
        from the temporal id channel of img_ids (channel 0) and frame_seqlen by
        division.

        Returns None when self.is_causal is False (bidirectional path).
        """
        if not self.is_causal:
            return None
        # img_ids: [B, L_img, 3] with channel 0 = temporal index.
        t_ids = img_ids[0, :, 0]
        num_frames = int(t_ids.max().item()) + 1
        assert img_len % num_frames == 0, f"img_len {img_len} not divisible by num_frames {num_frames}"
        frame_seqlen = img_len // num_frames
        mask = build_blockwise_causal_mask(
            num_frames=num_frames,
            frame_seqlen=frame_seqlen,
            num_streams=2,
            num_frame_per_block=self.num_frame_per_block,
            device=device,
            dtype=torch.bool,
        )
        # SDPA broadcasts a [Lq, Lk] mask over batch and heads.
        return mask

    def _build_teacher_forcing_causal_mask(
        self,
        img_ids: Tensor,
        img_len: int,
        device,
        dtype,
        num_clean_frames: int | None = None,
        raymap_ids: Tensor | None = None,
    ):
        if self.ar_teacher_forcing_mode != "clean_noisy":
            return None
        frame_seqlen = self._validate_teacher_forcing_ids(
            img_ids,
            img_len,
            num_clean_frames=num_clean_frames,
            raymap_ids=raymap_ids,
        )
        return build_teacher_forcing_causal_mask(
            num_frames=num_clean_frames
            if num_clean_frames is not None
            else int(torch.unique(img_ids[0, :, 0].long()).numel()),
            frame_seqlen=frame_seqlen,
            num_frame_per_block=self.num_frame_per_block,
            segment_branches=("clean", "noisy", "clean", "noisy"),
            device=device,
            dtype=torch.bool,
        )

    def _validate_teacher_forcing_ids(
        self,
        img_ids: Tensor,
        img_len: int,
        *,
        num_clean_frames: int | None = None,
        raymap_ids: Tensor | None = None,
    ) -> int:
        if num_clean_frames is None:
            t_ids = img_ids[0, :, 0].long()
            num_clean_frames = int(torch.unique(t_ids).numel())
        if num_clean_frames <= 0:
            raise ValueError(f"teacher forcing expects positive clean frame count, got {num_clean_frames}")
        if img_len % (2 * num_clean_frames) != 0:
            raise ValueError(
                "teacher-forcing img_len must be divisible by 2*T: "
                f"img_len={img_len}, num_clean_frames={num_clean_frames}"
            )
        frame_seqlen = img_len // (2 * num_clean_frames)
        img_t_ids = img_ids[0, :, 0].long()
        ids_to_validate = [("img_ids", img_t_ids)]
        if raymap_ids is not None:
            raymap_t_ids = raymap_ids[0, :, 0].long()
            if raymap_t_ids.shape != img_t_ids.shape:
                raise ValueError(
                    "teacher-forcing raymap_ids temporal ids must match img_ids shape: "
                    f"raymap={tuple(raymap_t_ids.shape)}, img={tuple(img_t_ids.shape)}"
                )
            if not torch.equal(raymap_t_ids, img_t_ids):
                raise ValueError("teacher-forcing raymap_ids temporal ids must match img_ids")
            ids_to_validate.append(("raymap_ids", raymap_t_ids))
        expected_t_ids = (
            torch.arange(num_clean_frames, device=img_t_ids.device, dtype=img_t_ids.dtype)
            .repeat_interleave(frame_seqlen)
            .repeat(2)
        )
        for name, t_ids in ids_to_validate:
            if int(t_ids.min().item()) < 0 or int(t_ids.max().item()) >= num_clean_frames:
                raise ValueError(
                    f"teacher-forcing {name} temporal ids must be repeated clean positions "
                    f"0..T-1; got min={int(t_ids.min().item())}, "
                    f"max={int(t_ids.max().item())}, T={num_clean_frames}"
                )
            if not torch.equal(t_ids, expected_t_ids):
                raise ValueError(
                    f"teacher-forcing {name} temporal ids must be frame-major repeated as "
                    "[0..T-1, 0..T-1] so clean/noisy branches share RoPE positions"
                )
        return frame_seqlen

    def _get_cached_flex_block_mask(
        self,
        *,
        mode: str,
        num_frames: int,
        frame_seqlen: int,
        device,
    ):
        key = (
            mode,
            int(num_frames),
            int(frame_seqlen),
            int(self.num_frame_per_block),
            str(device),
        )
        block_mask = self._flex_block_mask_cache.get(key)
        if block_mask is not None:
            return block_mask
        if mode == "normal":
            layout = build_normal_token_layout(
                num_frames=num_frames,
                frame_seqlen=frame_seqlen,
                num_frame_per_block=self.num_frame_per_block,
                device=device,
            )
        elif mode == "teacher_forcing":
            layout = build_teacher_forcing_token_layout(
                num_frames=num_frames,
                frame_seqlen=frame_seqlen,
                num_frame_per_block=self.num_frame_per_block,
                device=device,
            )
        else:
            raise ValueError(f"unsupported flex block mask mode: {mode}")
        block_mask = build_flex_block_mask(layout)
        self._flex_block_mask_cache[key] = block_mask
        return block_mask

    def _build_causal_block_mask(self, img_ids: Tensor, img_len: int, device):
        if not self.is_causal:
            return None
        t_ids = img_ids[0, :, 0]
        num_frames = int(t_ids.max().item()) + 1
        if img_len % num_frames != 0:
            raise ValueError(f"img_len {img_len} must be divisible by num_frames {num_frames}")
        return self._get_cached_flex_block_mask(
            mode="normal",
            num_frames=num_frames,
            frame_seqlen=img_len // num_frames,
            device=device,
        )

    def _build_teacher_forcing_block_mask(
        self,
        img_ids: Tensor,
        img_len: int,
        device,
        num_clean_frames: int | None = None,
        raymap_ids: Tensor | None = None,
    ):
        if self.ar_teacher_forcing_mode != "clean_noisy":
            return None
        if num_clean_frames is None:
            t_ids = img_ids[0, :, 0].long()
            num_clean_frames = int(torch.unique(t_ids).numel())
        frame_seqlen = self._validate_teacher_forcing_ids(
            img_ids,
            img_len,
            num_clean_frames=num_clean_frames,
            raymap_ids=raymap_ids,
        )
        return self._get_cached_flex_block_mask(
            mode="teacher_forcing",
            num_frames=num_clean_frames,
            frame_seqlen=frame_seqlen,
            device=device,
        )

    def _forward_blocks_with_mask(
        self,
        img: Tensor,
        raymap: Tensor,
        vec: Tensor,
        pe: Tensor,
        attn_mask,
        block_mask=None,
    ):
        for block in self.double_blocks:
            block._attn_mask = attn_mask
            block._block_mask = block_mask
        for block in self.single_blocks:
            block._attn_mask = attn_mask
            block._block_mask = block_mask

        if self.config.grad_ckpt_settings:
            ckpt_depth_double = self.config.grad_ckpt_settings[0]
            for block in self.double_blocks[:ckpt_depth_double]:
                img, raymap = block(img, raymap, vec, pe)

            for block in self.double_blocks[ckpt_depth_double:]:
                img, raymap = block(img, raymap, vec, pe)

            ckpt_depth_single = self.config.grad_ckpt_settings[1]
            img = torch.cat((raymap, img), 1)
            for block in self.single_blocks[:ckpt_depth_single]:
                img = block(img, vec, pe)

            for block in self.single_blocks[ckpt_depth_single:]:
                img = block(img, vec, pe)
            img = img[:, raymap.shape[1] :, ...]
        else:
            for block in self.double_blocks:
                img, raymap = block(img, raymap, vec, pe)

            img = torch.cat((raymap, img), 1)
            for block in self.single_blocks:
                img = block(img, vec, pe)
            img = img[:, raymap.shape[1] :, ...]

        return self.final_layer(img, vec)

    def init_kv_cache(
        self,
        *,
        batch_size: int,
        max_tokens: int,
        device,
        dtype,
    ) -> MMDiTKVCache:
        return MMDiTKVCache.init(
            num_double_blocks=len(self.double_blocks),
            num_single_blocks=len(self.single_blocks),
            batch_size=batch_size,
            num_heads=self.num_heads,
            max_tokens=max_tokens,
            head_dim=self.hidden_size // self.num_heads,
            device=device,
            dtype=dtype,
        )

    def init_sp_kv_cache(
        self,
        *,
        batch_size: int,
        max_tokens: int,
        sp_size: int,
        device,
        dtype,
        max_cache_bytes_per_rank: int | None = None,
        allow_head_padding: bool = False,
    ) -> MMDiTKVCache:
        if sp_size <= 1:
            raise ValueError(f"init_sp_kv_cache requires sp_size > 1, got {sp_size}")
        remainder = self.num_heads % sp_size
        if remainder and not allow_head_padding:
            raise ValueError(f"num_heads({self.num_heads}) is not divisible by sp_size({sp_size})")
        exchanged_heads = self.num_heads if remainder == 0 else self.num_heads + sp_size - remainder
        heads_after_all_to_all = exchanged_heads // sp_size
        head_dim = self.hidden_size // self.num_heads
        num_layers = len(self.double_blocks) + len(self.single_blocks)
        bytes_per_elem = torch.empty((), dtype=dtype).element_size()
        estimated_bytes = (
            num_layers * 2 * batch_size * heads_after_all_to_all * max_tokens * head_dim * bytes_per_elem
        )
        if max_cache_bytes_per_rank is not None and estimated_bytes > max_cache_bytes_per_rank:
            raise ValueError(
                "SP KV cache allocation exceeds per-rank budget: "
                f"estimated={estimated_bytes}, budget={max_cache_bytes_per_rank}"
            )
        return MMDiTKVCache.init_sp_attention_layout(
            num_double_blocks=len(self.double_blocks),
            num_single_blocks=len(self.single_blocks),
            batch_size=batch_size,
            heads_after_all_to_all=heads_after_all_to_all,
            max_tokens=max_tokens,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
        )

    def _forward_with_kv_cache_impl(
        self,
        img: Tensor,
        img_ids: Tensor,
        raymap: Tensor,
        raymap_ids: Tensor,
        timesteps: Tensor,
        cond: Tensor = None,
        kv_cache: MMDiTKVCache = None,
        cache_mode: str | None = None,
        frame_id: int | None = None,
        allow_training: bool = False,
        rollback_on_error: bool = True,
        inference_invariant_cache: dict | None = None,
        timestep_cache_key: int | float | tuple | None = None,
        return_output: bool = True,
        r_timesteps: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        if kv_cache is None:
            raise ValueError("forward_with_kv_cache requires kv_cache")
        if self.training and not allow_training:
            raise ValueError("forward_with_kv_cache is inference-only")
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            allow_dp_infer = (
                os.environ.get("OMNINWM_ALLOW_DP_INFERENCE_KV_CACHE", "0") == "1"
                and not torch.is_grad_enabled()
            )
            if not allow_dp_infer:
                raise NotImplementedError(
                    "non-SP KV-cache forward currently supports non-distributed models only"
                )
        if not self.is_causal:
            raise ValueError("forward_with_kv_cache requires is_causal=True")
        if self.cross_view_list or self.mv_order_map is not None:
            raise NotImplementedError("KV-cache inference currently supports single-view models only")
        if frame_id is None:
            frame_id = extract_single_temporal_frame_id(img_ids, raymap_ids)
        else:
            frame_id = int(frame_id)
        kv_cache.validate_frame_request(frame_id, cache_mode)
        cache_snapshot = None
        if rollback_on_error and cache_mode in {
            "append",
            "read_append",
            "read_append_first_of_two",
        }:
            cache_snapshot = kv_cache.snapshot_state()

        try:
            fused_two_frame_parity = cache_mode == "read_append_first_of_two"
            img, raymap, vec, pe = self.prepare_block_inputs(
                img,
                img_ids,
                raymap,
                raymap_ids,
                timesteps,
                cond,
                r_timesteps,
                inference_invariant_cache=inference_invariant_cache,
                frame_id=frame_id,
                timestep_cache_key=timestep_cache_key,
                per_frame_time_projection=fused_two_frame_parity,
            )
            modulations = (
                self.prepare_inference_modulations(
                    vec,
                    inference_invariant_cache=inference_invariant_cache,
                    timestep_cache_key=timestep_cache_key,
                    per_frame=fused_two_frame_parity,
                )
                if inference_invariant_cache is not None
                else None
            )

            for idx, block in enumerate(self.double_blocks):
                img, raymap = block(
                    img=img,
                    raymap=raymap,
                    vec=vec,
                    pe=pe,
                    kv_cache=kv_cache.double[idx].combined,
                    cache_mode=cache_mode,
                    cache_frame_id=frame_id,
                    precomputed_modulation=(modulations["double"][idx] if modulations is not None else None),
                )

            img = torch.cat((raymap, img), 1)
            raymap_len = raymap.shape[1]
            for idx, block in enumerate(self.single_blocks):
                img = block(
                    img,
                    vec=vec,
                    pe=pe,
                    kv_cache=kv_cache.single[idx].single,
                    cache_mode=cache_mode,
                    cache_frame_id=frame_id,
                    precomputed_modulation=(modulations["single"][idx] if modulations is not None else None),
                )
            if return_output:
                img = img[:, raymap_len:, ...]
                out = self.final_layer(
                    img,
                    vec,
                    precomputed_modulation=(modulations["final"] if modulations is not None else None),
                    per_frame_modulation=fused_two_frame_parity,
                    split_two_frames=fused_two_frame_parity,
                )
            else:
                out = None
            kv_cache.commit_frame_request(frame_id, cache_mode)
            return out
        except Exception:
            if cache_snapshot is not None:
                kv_cache.restore_state(cache_snapshot)
            raise

    def forward_with_kv_cache(
        self,
        img: Tensor,
        img_ids: Tensor,
        raymap: Tensor,
        raymap_ids: Tensor,
        timesteps: Tensor,
        cond: Tensor = None,
        kv_cache: MMDiTKVCache = None,
        cache_mode: str | None = None,
        r_timesteps: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        return self._forward_with_kv_cache_impl(
            img=img,
            img_ids=img_ids,
            raymap=raymap,
            raymap_ids=raymap_ids,
            timesteps=timesteps,
            cond=cond,
            r_timesteps=r_timesteps,
            kv_cache=kv_cache,
            cache_mode=cache_mode,
            allow_training=False,
            **kwargs,
        )

    def forward_with_kv_cache_train(
        self,
        img: Tensor,
        img_ids: Tensor,
        raymap: Tensor,
        raymap_ids: Tensor,
        timesteps: Tensor,
        cond: Tensor = None,
        kv_cache: MMDiTKVCache = None,
        cache_mode: str | None = None,
        r_timesteps: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        return self._forward_with_kv_cache_impl(
            img=img,
            img_ids=img_ids,
            raymap=raymap,
            raymap_ids=raymap_ids,
            timesteps=timesteps,
            cond=cond,
            r_timesteps=r_timesteps,
            kv_cache=kv_cache,
            cache_mode=cache_mode,
            allow_training=True,
            **kwargs,
        )

    def forward_ckpt(
        self,
        img: Tensor,
        img_ids: Tensor,
        raymap: Tensor,
        raymap_ids: Tensor,
        timesteps: Tensor,
        cond: Tensor = None,
        r_timesteps: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        img, raymap, vec, pe = self.prepare_block_inputs(
            img, img_ids, raymap, raymap_ids, timesteps, cond, r_timesteps
        )

        if self.causal_attention_impl == "flex_blockmask":
            attn_mask = None
            block_mask = self._build_causal_block_mask(img_ids, img.shape[1], img.device)
        else:
            attn_mask = self._build_causal_mask(img_ids, img.shape[1], img.device, img.dtype)
            block_mask = None

        return self._forward_blocks_with_mask(img, raymap, vec, pe, attn_mask, block_mask=block_mask)

    def forward_selective_ckpt(
        self,
        img: Tensor,
        img_ids: Tensor,
        raymap: Tensor,
        raymap_ids: Tensor,
        timesteps: Tensor,
        cond: Tensor = None,
        r_timesteps: Tensor | None = None,
        **kwargs,
    ) -> Tensor:

        img, raymap, vec, pe = self.prepare_block_inputs(
            img, img_ids, raymap, raymap_ids, timesteps, cond, r_timesteps
        )

        if self.causal_attention_impl == "flex_blockmask":
            attn_mask = None
            block_mask = self._build_causal_block_mask(img_ids, img.shape[1], img.device)
        else:
            attn_mask = self._build_causal_mask(img_ids, img.shape[1], img.device, img.dtype)
            block_mask = None

        return self._forward_blocks_with_mask(img, raymap, vec, pe, attn_mask, block_mask=block_mask)

    def forward_teacher_forcing(
        self,
        img: Tensor,
        img_ids: Tensor,
        raymap: Tensor,
        raymap_ids: Tensor,
        timesteps: Tensor,
        cond: Tensor = None,
        r_timesteps: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        if self.ar_teacher_forcing_mode != "clean_noisy":
            raise ValueError("forward_teacher_forcing requires ar_teacher_forcing_mode='clean_noisy'")

        img, raymap, vec, pe = self.prepare_block_inputs(
            img, img_ids, raymap, raymap_ids, timesteps, cond, r_timesteps
        )
        if self.causal_attention_impl == "flex_blockmask":
            attn_mask = None
            block_mask = self._build_teacher_forcing_block_mask(
                img_ids,
                img.shape[1],
                img.device,
                num_clean_frames=timesteps.shape[1] // 2 if timesteps.dim() == 2 else None,
                raymap_ids=raymap_ids,
            )
        else:
            attn_mask = self._build_teacher_forcing_causal_mask(
                img_ids,
                img.shape[1],
                img.device,
                img.dtype,
                num_clean_frames=timesteps.shape[1] // 2 if timesteps.dim() == 2 else None,
                raymap_ids=raymap_ids,
            )
            block_mask = None
        return self._forward_blocks_with_mask(img, raymap, vec, pe, attn_mask, block_mask=block_mask)


def Flux(
    cache_dir: str = None,
    from_pretrained: str = None,
    device_map: str | torch.device = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
    strict_load: bool = False,
    **kwargs,
) -> MMDiTModel:
    config = MMDiTConfig(
        from_pretrained=from_pretrained,
        cache_dir=cache_dir,
        **kwargs,
    )
    low_precision_init = from_pretrained is not None and len(from_pretrained) > 0
    if low_precision_init:
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch_dtype)
    with torch.device(device_map):
        model = MMDiTModel(config)
    if low_precision_init:
        torch.set_default_dtype(default_dtype)
    else:
        model = model.to(torch_dtype)
    if from_pretrained:
        model = load_checkpoint(
            model,
            from_pretrained,
            cache_dir=cache_dir,
            device_map=device_map,
            strict=strict_load,
        )
    return model
