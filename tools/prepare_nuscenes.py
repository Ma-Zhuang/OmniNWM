"""Extract one CAM_FRONT image, calibrations and a camera-time ego trajectory."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def transform(record):
    pose = np.eye(4)
    w, x, y, z = record["rotation"]
    pose[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    pose[:3, 3] = record["translation"]
    return pose


def prepare(db, scene_name, start, frames):
    if frames < 5 or (frames - 1) % 4 or start < 0:
        raise ValueError("Expected start >= 0 and 4k + 1 frames, k >= 1")
    scene = next((s for s in db.scene if s["name"] == scene_name), None)
    if scene is None:
        raise ValueError(f"Unknown scene {scene_name} in {db.version}")
    sample = db.get("sample", scene["first_sample_token"])
    lidar = db.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_to_ego = transform(db.get("calibrated_sensor", lidar["calibrated_sensor_token"]))

    token = sample["data"]["CAM_FRONT"]
    rows = []
    for i in range(start + frames):
        if not token:
            raise ValueError("The requested clip extends past the scene")
        row = db.get("sample_data", token)
        if i >= start:
            rows.append(row)
        token = row["next"]
    camera = db.get("calibrated_sensor", rows[0]["calibrated_sensor_token"])
    image = Image.open(Path(db.dataroot) / rows[0]["filename"]).convert("RGB")
    if image.size != (1600, 900):
        raise ValueError("Expected a native nuScenes CAM_FRONT image")
    image = image.resize((800, 450), Image.Resampling.BICUBIC).crop((0, 1, 800, 449))
    K = np.asarray(camera["camera_intrinsic"], dtype=np.float64)
    # The trained ray grid uses per-axis scale factors before the crop offset.
    K_ray = K.copy()
    K_ray[0] *= 100 / 1600
    K_ray[1] *= 56 / 900
    K[:2] *= 0.5
    K[1, 2] -= 1
    poses = np.stack([transform(db.get("ego_pose", r["ego_pose_token"])) for r in rows])
    times = np.array([r["timestamp"] for r in rows], dtype=np.int64)
    return dict(
        image=np.asarray(image),
        K=K,
        K_ray=K_ray,
        T_ego_cam=transform(camera),
        T_lidar_ego=np.linalg.inv(lidar_to_ego),
        T_world_ego=poses,
        time_s=(times - times[0]) * 1e-6,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--output", type=Path, default=Path("outputs/input.npz"))
    args = parser.parse_args()
    from nuscenes.nuscenes import NuScenes

    db = NuScenes(version=args.version, dataroot=str(args.root), verbose=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **prepare(db, args.scene, args.start, args.frames))


if __name__ == "__main__":
    main()
