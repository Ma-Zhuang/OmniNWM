from __future__ import annotations

from typing import Literal

import torch

RaymapEncoding = Literal["clip_relative", "frame_incremental"]


def _geometry_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Evaluate small geometry products without the model's TF32 GEMM policy."""
    return (left.unsqueeze(-1) * right.unsqueeze(-3)).sum(dim=-2)


def _validate_pose_sequence(poses: torch.Tensor, *, name: str) -> None:
    if (
        not torch.is_tensor(poses)
        or poses.ndim != 4
        or poses.shape[-2:] != (4, 4)
        or poses.shape[0] == 0
        or poses.shape[1] == 0
    ):
        raise ValueError(f"{name} must have non-empty shape [B,T,4,4]")
    if poses.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must retain FP32 or FP64 geometry")
    if not torch.isfinite(poses).all().item():
        raise ValueError(f"{name} must contain only finite values")
    with torch.autocast(device_type=poses.device.type, enabled=False):
        expected_row = torch.zeros_like(poses[..., 3, :])
        expected_row[..., 3] = 1
        rotation = poses[..., :3, :3]
        identity = torch.eye(3, device=poses.device, dtype=poses.dtype)
        if (
            not torch.allclose(poses[..., 3, :], expected_row, atol=1e-6, rtol=0)
            or not torch.allclose(
                _geometry_matmul(rotation.transpose(-1, -2), rotation),
                identity.expand_as(rotation),
                atol=1e-4,
                rtol=0,
            )
            or not (torch.linalg.det(rotation) > 0).all().item()
        ):
            raise ValueError(f"{name} must contain proper SE(3) transforms")


def _relative_ego_poses(ego_poses: torch.Tensor, encoding: RaymapEncoding) -> torch.Tensor:
    if not isinstance(encoding, str) or encoding not in ("clip_relative", "frame_incremental"):
        raise ValueError(f"Unsupported raymap encoding: {encoding!r}")
    with torch.autocast(device_type=ego_poses.device.type, enabled=False):
        if encoding == "clip_relative":
            references = ego_poses[:, :1].expand_as(ego_poses)
        else:
            references = torch.cat((ego_poses[:, :1], ego_poses[:, :-1]), dim=1)
        reference_rotation_inverse = references[..., :3, :3].transpose(-1, -2)
        relative = torch.zeros_like(ego_poses)
        relative[..., :3, :3] = _geometry_matmul(reference_rotation_inverse, ego_poses[..., :3, :3])
        relative[..., :3, 3:4] = _geometry_matmul(
            reference_rotation_inverse,
            ego_poses[..., :3, 3:4] - references[..., :3, 3:4],
        )
        relative[..., 3, 3] = 1
        relative[:, 0] = torch.eye(4, device=relative.device, dtype=relative.dtype)
    if not torch.isfinite(relative).all().item():
        raise ValueError("Relative ego poses overflowed the geometry dtype")
    return relative


@torch.no_grad()
def encode_single_view_raymap(
    ego_poses: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_to_ego: torch.Tensor,
    *,
    height: int,
    width: int,
    encoding: RaymapEncoding = "clip_relative",
) -> torch.Tensor:
    """Build CAM_FRONT Pluecker [moment,direction] conditions [B,6,T,H,W].

    Inputs are sampled ego poses [B,T,4,4], resized/cropped ray-grid intrinsics
    [B,T,4] in (fx,fy,cx,cy) order, and matching full extrinsics [B,T,4,4].
    Directions are unit vectors. As in the existing single-view dataset,
    ray origins are ego origins and extrinsic translation is NOT added.
    Output uses FP64 if any input is FP64, otherwise FP32; cast only afterward.
    This function does not sample time, rescale speed, crop images, or rebase KV.
    """
    for name, size in (("height", height), ("width", width)):
        if type(size) is not int or size <= 0:
            raise ValueError(f"{name} must be a positive integer")
    _validate_pose_sequence(ego_poses, name="ego_poses")
    _validate_pose_sequence(camera_to_ego, name="camera_to_ego")
    if camera_to_ego.shape != ego_poses.shape:
        raise ValueError("camera_to_ego must match ego_poses shape [B,T,4,4]")
    if (
        not torch.is_tensor(intrinsics)
        or intrinsics.shape != ego_poses.shape[:2] + (4,)
        or intrinsics.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("intrinsics must be FP32 or FP64 [B,T,4] (fx,fy,cx,cy)")
    if intrinsics.device != ego_poses.device or camera_to_ego.device != ego_poses.device:
        raise ValueError("All raymap geometry must be on the same device")
    if not torch.isfinite(intrinsics).all().item() or not (intrinsics[..., :2] > 0).all().item():
        raise ValueError("intrinsics must be finite with positive fx and fy")
    compute_dtype = (
        torch.float64
        if any(value.dtype == torch.float64 for value in (ego_poses, intrinsics, camera_to_ego))
        else torch.float32
    )
    relative = _relative_ego_poses(ego_poses.to(dtype=compute_dtype), encoding)
    with torch.autocast(device_type=ego_poses.device.type, enabled=False):
        camera_rotation = _geometry_matmul(
            relative[..., :3, :3], camera_to_ego[..., :3, :3].to(dtype=compute_dtype)
        )
        pixel_rows, pixel_columns = torch.meshgrid(
            torch.arange(height, device=ego_poses.device, dtype=compute_dtype),
            torch.arange(width, device=ego_poses.device, dtype=compute_dtype),
            indexing="ij",
        )
        focal_x, focal_y, center_x, center_y = intrinsics.to(dtype=compute_dtype).chunk(4, dim=-1)
        directions = torch.stack(
            (
                (pixel_columns.reshape(1, 1, -1) + 0.5 - center_x) / focal_x,
                (pixel_rows.reshape(1, 1, -1) + 0.5 - center_y) / focal_y,
                torch.ones(
                    *ego_poses.shape[:2],
                    height * width,
                    device=ego_poses.device,
                    dtype=compute_dtype,
                ),
            ),
            dim=-1,
        )
        direction_norm = directions.norm(dim=-1, keepdim=True)
        directions = directions / direction_norm
        rays_direction = _geometry_matmul(directions, camera_rotation.transpose(-1, -2))
        rays_origin = relative[..., :3, 3].unsqueeze(-2).expand_as(rays_direction)
        moments = torch.cross(rays_origin, rays_direction, dim=-1)
        raymap = torch.cat((moments, rays_direction), dim=-1)
        raymap = raymap.reshape(*ego_poses.shape[:2], height, width, 6)
        raymap = raymap.permute(0, 4, 1, 2, 3).contiguous()
    if not torch.isfinite(raymap).all().item() or not torch.isfinite(direction_norm).all().item():
        raise ValueError("Raymap geometry must remain finite with unit directions")
    return raymap
