"""Frame-incremental AnyFlow sampling for the released video generators."""

import torch
from einops import rearrange


def pack(x):
    return rearrange(x, "b c t (h i) (w j) -> b (t h w) (c i j)", i=2, j=2)


@torch.inference_mode()
def sample_video(
    model, rays, cond, *, steps, generator, context_noise, kv_cache_sink_frames,
    kv_cache_window_size, on_frame=None,
):
    """Denoise one latent frame at a time, keeping the first frame in the rolling cache."""
    batch, _, frames, height, width = rays.shape
    device, dtype = rays.device, rays.dtype
    h, w = height // 2, width // 2
    window = min(frames, kv_cache_window_size)
    # Both image and ray tokens contribute to the cache. The current frame
    # participates in attention but only previous frames need persistent storage.
    tokens = 2 * h * w
    cache = model.init_kv_cache(
        batch_size=batch, max_tokens=(window - 1) * tokens, device=device, dtype=dtype
    )
    cache.configure_rolling_window(
        tokens_per_frame=tokens, max_visible_frames=window,
        global_start_frame=0, sink_frames=kv_cache_sink_frames,
    )
    invariants = {}
    times = {
        t: torch.full((batch, 1), float(t), device=device, dtype=torch.float32) / 1000
        for t in [*steps, 0, context_noise]
    }
    ids = torch.zeros(batch, h, w, 3, device=device, dtype=dtype)
    ids[..., 1] = torch.arange(h, device=device)[:, None]
    ids[..., 2] = torch.arange(w, device=device)
    ids = ids.flatten(1, 2)
    shape = (batch, 48, 1, height, width)
    outputs = []
    for index in range(frames):
        ids[..., 0] = index
        inputs = dict(
            img_ids=ids, raymap=rays[:, :, index:index + 1], raymap_ids=ids,
            cond=pack(cond[:, :, index:index + 1]), kv_cache=cache, frame_id=index,
            inference_invariant_cache=invariants, rollback_on_error=False,
        )
        x = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        for t, r in zip(steps, [*steps[1:], 0]):
            velocity = model.forward_with_kv_cache(
                img=pack(x), timesteps=times[t], r_timesteps=times[r],
                timestep_cache_key=("anyflow", t, r), cache_mode="read", **inputs,
            )
            velocity = rearrange(
                velocity, "b (h w) (c i j) -> b c 1 (h i) (w j)", h=h, w=w, i=2, j=2
            )
            # Keep the Euler update in FP32 and round only at the next model input.
            if r:
                x = (x.float() - ((t - r) / 1000) * velocity.float()).to(dtype)
            else:
                x = x.float() - times[t].view(batch, 1, 1, 1, 1) * velocity.float()
        outputs.append(x)
        if on_frame is not None:
            on_frame(index, x.transpose(1, 2))
        if index + 1 < frames:
            # Refresh history at the training noise level, with equal endpoints.
            t = context_noise
            context = x.to(dtype)
            if t:
                noise = torch.randn(shape, device=device, dtype=dtype, generator=generator)
                weight = 1 - times[t].view(batch, 1, 1, 1, 1)
                context = (weight * context + (1 - weight) * noise).to(dtype)
            model.forward_with_kv_cache(
                img=pack(context), timesteps=times[t], r_timesteps=times[t],
                timestep_cache_key=("anyflow", t, t), cache_mode="read_append",
                return_output=False, **inputs,
            )
        invariants.get("frame_inputs", {}).pop(index, None)
    return torch.cat(outputs, dim=2).to(dtype)
