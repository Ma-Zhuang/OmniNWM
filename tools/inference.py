"""Generate a front-view RGB, depth and semantic sequence from a reference image."""

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from omninwm.raymap_encoding import encode_single_view_raymap
from omninwm.utils.causal_inference import sample_video

PALETTE = np.array(
    [
        (0, 0, 0),
        (0, 207, 191),
        (135, 206, 235),
        (255, 158, 0),
        (0, 0, 230),
        (255, 61, 99),
        (192, 192, 192),
        (75, 0, 75),
        (0, 175, 0),
    ],
    dtype=np.uint8,
)


def stream_seed(seed, index, stream):
    """Keep the reference encoder and rollout on independent random streams."""
    mask = (1 << 64) - 1

    def mix(value):
        value = (value + 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return value ^ (value >> 31)

    tags = {"vae": 0x5641455F53544733, "rollout": 0x43465F5354474533}
    return (mix(seed & mask) ^ mix(index ^ 0xD1B54A32D192ED03) ^ mix(0x8CB92BA72F3D8DD7) ^ tags[stream]) % (
        (1 << 63) - 1
    )


def make_rays(clip):
    poses = torch.from_numpy(clip["T_world_ego"][::4]).double()[None]
    extrinsics = torch.from_numpy(clip["T_ego_cam"]).double().expand_as(poses)
    k = clip["K_ray"]
    intrinsics = torch.tensor([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], dtype=torch.float64)
    return encode_single_view_raymap(
        poses,
        intrinsics.expand(1, poses.shape[1], 4),
        extrinsics,
        height=56,
        width=100,
        encoding="frame_incremental",
    )


def decode(vae, latents):
    vae.enable_temporal_tiling(True)
    rgb, depth, semantic = (vae.decode(z.contiguous())[0].float().cpu() for z in latents.chunk(3, dim=1))
    return decode_modalities(rgb, depth, semantic)


def decode_modalities(rgb, depth, semantic):
    """Convert decoder outputs [3,T,H,W] to the shared camera convention."""
    rgb = ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).numpy()
    depth = (depth.mean(0).clamp(-1, 1).numpy() + 1) * 50
    # Align native depth to the 800 x 450 camera crop shared by the spatial heads and renderer.
    u, v = np.meshgrid(np.arange(800, dtype=np.float32), np.arange(448, dtype=np.float32))
    depth = np.stack([cv2.remap(d, u, (v + 1) * (448 / 450), cv2.INTER_NEAREST) for d in depth])
    depth[(depth <= 0) | (depth >= 100) | ~np.isfinite(depth)] = 0
    colors = torch.from_numpy(PALETTE).float()
    labels = []
    for frame in semantic.unbind(1):
        x = (frame.permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5
        labels.append((colors.square().sum(1) - 2 * x @ colors.T).argmin(-1).byte().numpy())
    return rgb, depth, np.stack(labels)


def load_vae(weights):
    from omninwm.models.hunyuan_vae.autoencoder_kl_causal_3d import CausalVAE3D_HUNYUAN

    return CausalVAE3D_HUNYUAN(
        from_pretrained=str(weights / "hunyuan_vae.safetensors"), use_spatial_tiling=True
    ).eval()


def load_generator(args, cfg):
    from omninwm.models.mmdit.model import Flux

    folder = args.weights / f"{args.steps}step" / "model"
    return Flux(from_pretrained=str(folder), **cfg["model"]).eval()


def condition(vae, clip, args):
    rays = make_rays(clip).to(next(vae.parameters()))
    length = rays.shape[2]
    if len(clip["time_s"]) != 4 * length - 3:
        raise ValueError("Expected a clip of 4k + 1 frames")
    image = torch.from_numpy(clip["image"].copy()).permute(2, 0, 1)[None, :, None]
    image = (image.float() / 127.5 - 1).to(rays)
    seed = stream_seed(args.seed, args.sample_index, "vae")
    encoded = vae.encode(image, generator=torch.Generator(device=rays.device).manual_seed(seed))
    cond = encoded.new_zeros(1, 17, length, 56, 100)
    cond[:, 0, 0] = 1
    cond[:, 1:, :1] = encoded

    return rays, cond


def rollout(model, rays, cond, args, cfg, on_frame=None):
    seed = stream_seed(args.seed, args.sample_index, "rollout")
    return sample_video(
        model, rays, cond,
        steps=cfg["schedules"][str(args.steps)],
        generator=torch.Generator(device=rays.device).manual_seed(seed),
        on_frame=on_frame,
        **cfg["sampling"],
    )


@torch.inference_mode()
def generate(clip, args, cfg):
    vae = load_vae(args.weights)
    rays, cond = condition(vae, clip, args)
    model = load_generator(args, cfg)
    latents = rollout(model, rays, cond, args, cfg)
    del model
    torch.cuda.empty_cache()
    return decode(vae, latents)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("outputs/input.npz"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--weights", type=Path, default=Path("pretrained"))
    p.add_argument("--config", type=Path, default=Path("configs/inference.json"))
    p.add_argument("--steps", type=int, choices=[2, 4], default=4)
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--sample-index", type=int, default=0)
    args = p.parse_args()
    args.output = args.output or Path("outputs") / f"{args.steps}step"
    cfg = json.loads(args.config.read_text())
    with np.load(args.input) as data:
        clip = dict(data)
    rgb, depth, sem = generate(clip, args, cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    clip.pop("image")
    np.savez(args.output / "rollout.npz", rgb=rgb, depth_m=depth, semantic_id=sem, **clip)
    imageio.mimwrite(args.output / "rgb.mp4", rgb, fps=12, quality=9)
    with imageio.get_writer(args.output / "depth.mp4", fps=12, quality=9) as writer:
        for frame in depth:
            scaled = np.clip((frame - 1) * (255 / 79), 0, 255).astype(np.uint8)
            writer.append_data(cv2.applyColorMap(scaled, cv2.COLORMAP_VIRIDIS)[:, :, ::-1])
    imageio.mimwrite(args.output / "semantic.mp4", PALETTE[sem], fps=12, quality=9)


if __name__ == "__main__":
    main()
