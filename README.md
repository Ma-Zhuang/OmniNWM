<div align="center">

<img src="demo/mark.svg" width="64" alt="">

# OmniNWM-fast

### Real-Time Interactive 4D World Modeling for Autonomous Driving

<a href="https://arxiv.org/abs/2612.46525"><img src="assets/images/paper.svg" alt="Paper on arXiv"></a>
<a href="https://omninwm-fast.pages.dev/"><img src="assets/images/project.svg" alt="Project page"></a>
<a href="https://huggingface.co/Arlolo0/omninwm-fast/tree/main"><img src="assets/images/models.svg" alt="Weights on Hugging Face"></a>
<a href="demo/README.md"><img src="assets/images/studio.svg" alt="Interactive demo"></a>

</div>

**Steer the car to change what happens next. Freeze time and move the camera to see the same moment from another angle.** OmniNWM-fast starts from one front-camera image and generates RGB, metric depth and semantics. Each frame updates a 4D Gaussian map and feeds a joint occupancy and LiDAR predictor.

<a href="assets/videos/studio.mp4"><img src="assets/videos/studio.webp" width="100%" alt="Drive Studio replay of a junction with a projected path, depth, semantics, occupancy, LiDAR, a 3D map and two camera views"></a>

<p align="center">
  <a href="#quick-start"><b>Run Drive Studio</b></a> &nbsp; · &nbsp;
  <a href="https://omninwm-fast.pages.dev/#demos">Explore online</a> &nbsp; · &nbsp;
  <a href="#generate-video"><b>Generate video</b></a> &nbsp; · &nbsp;
  <a href="#gallery">Gallery</a> &nbsp; · &nbsp;
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="#releases">Releases</a>
</p>

## Quick start

**v0.1 · Drive Studio Replay** includes a daytime junction and a night drive. Both run locally with Python 3.11+ and a browser. No GPU, weights or package installation required.

```bash
git clone --depth 1 --branch fast https://github.com/Ma-Zhuang/OmniNWM.git
cd OmniNWM
python -m tools.serve
```

Open [localhost:8084](http://127.0.0.1:8084). Press **Space** to pause, drag the **4D Gaussian field** to orbit the scene, then step through the recording with **← / →**. Switch to **Night drive** to inspect the oncoming headlights and their LiDAR returns.

The map responds to your mouse. The driving sequence and camera sweep are recorded model outputs. [Full controls](demo/README.md) · [Live driving preview](assets/videos/keyboard.mp4)

## Generate video

**v0.2** takes one front-camera image and a recorded ego trajectory. Choose two or four denoising steps to generate synchronized RGB, metric depth and nine-class semantics at 448 × 800.

### Install

Run the commands from the repository root on Linux with a BF16-capable NVIDIA GPU and a CUDA toolkit matching PyTorch. The example uses CUDA 12.4.

```bash
conda create -n omninwm-fast python=3.11 -y
conda activate omninwm-fast
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

### Prepare a trajectory

Keep the original [nuScenes](https://www.nuscenes.org/nuscenes) directory layout under `data/nuscenes`. This example uses the trainval split. For nuScenes mini, use `--version v1.0-mini --scene scene-0061`.

```bash
python -m tools.prepare_nuscenes --root data/nuscenes --scene scene-0562 --frames 33
```

The command saves `outputs/input.npz` with the first CAM_FRONT image, calibration and ego poses at camera timestamps. Only the first image is read. Use `--start` to offset the first camera frame and choose a length of `4k + 1` frames, such as 17, 33 or 65.

### Run inference

Download the [shared VAE and one generator](https://huggingface.co/Arlolo0/omninwm-fast/tree/main). Set `STEPS=2` or `STEPS=4` before running the same commands. Each generator occupies about 24 GB on disk.

```bash
STEPS=4
hf download Arlolo0/omninwm-fast --local-dir pretrained --include "${STEPS}step/model/*" "hunyuan_vae.safetensors"
python -m tools.inference --steps "$STEPS" --input outputs/input.npz --seed 1024
```

The [inference config](configs/inference.json) selects the corresponding schedule. Each run writes to `outputs/4step/` or `outputs/2step/`.

| Output | Contents |
| --- | --- |
| `rgb.mp4`, `depth.mp4`, `semantic.mp4` | Synchronized 12 FPS previews. Depth uses Viridis from 1 to 80 m. |
| `rollout.npz` | RGB frames (`rgb`), depth in meters (`depth_m`, zero for invalid pixels), class IDs (`semantic_id`), calibration, poses and timestamps. |

## Gallery

### One starting image, three trajectories

The same intersection evolves differently as the driving commands change. Compare the lane markings and the position of the lead car across the three rollouts.

<a href="assets/videos/control.mp4"><img src="assets/videos/control.webp" width="100%" alt="Three action-conditioned rollouts from one intersection"></a>

### Keyboard driving

This recording shows the live system responding to steering and throttle inputs. Watch the route projected onto the front view as the vehicle turns.

<a href="assets/videos/keyboard.mp4"><img src="assets/videos/keyboard.webp" width="100%" alt="Live driving interface with keyboard input, generated camera views and 3D sensor predictions"></a>

### From a front camera to 3D sensors

The joint sensor head predicts semantic occupancy and LiDAR returns from the same generated sequence. Compare the vehicles ahead across all three views.

<a href="assets/videos/sensors.mp4"><img src="assets/videos/sensors.webp" width="100%" alt="Front camera, semantic occupancy and predicted LiDAR points"></a>

### Move the camera, freeze the scene

The map shows the viewing position. In the rendered view, nearby lane markings shift farther than the buildings behind them.

<a href="assets/videos/viewpoint.mp4"><img src="assets/videos/viewpoint.webp" width="100%" alt="A lateral camera sweep at a fixed scene time beside the Gaussian map"></a>

### Day and night

Each replay shows RGB, depth and semantics above occupancy, LiDAR and a refined camera view.

<p align="center">
  <a href="assets/videos/day.mp4"><img src="assets/videos/day.webp" width="49%" alt="Daytime junction across six synchronized views"></a>
  <a href="assets/videos/night.mp4"><img src="assets/videos/night.webp" width="49%" alt="Night drive across six synchronized views"></a>
</p>

### Rain and cross-dataset transfer

Left, rainy traffic on nuScenes. Right, a zero-shot rollout on a winding nuPlan road.

<p align="center">
  <a href="assets/videos/rain.mp4"><img src="assets/videos/rain.webp" width="49%" alt="Wet street and reflections in nuScenes"></a>
  <a href="assets/videos/nuplan.mp4"><img src="assets/videos/nuplan.webp" width="49%" alt="Zero-shot transfer to nuPlan on a tree-lined bend"></a>
</p>

## How it works

<img src="assets/images/architecture.png" width="100%" alt="Architecture of the causal generator, online Gaussian reconstruction, RGB refiner and joint 3D sensor head">

1. **Generate.** Ego motion conditions a two- or four-step causal model that predicts aligned RGB, metric depth and nine-class semantics.
2. **Reconstruct.** The model accumulates observations in a persistent 4D Gaussian field. A history-guided refiner fills gaps in the displayed RGB without modifying the map.
3. **Predict sensors.** A shared encoder combines temporally aligned features to predict semantic occupancy and LiDAR returns in the front view.

## Results

[Paper](https://arxiv.org/abs/2612.46525) · [Detailed comparisons](https://omninwm-fast.pages.dev/#results)

| Task | Setting | Paper result |
| --- | --- | ---: |
| RGB streaming | 2 steps · 8 × H100 | **31.5 FPS** |
| RGB streaming | 4 steps · 8 × H100 | **19.2 FPS** |
| 16-second rollout FVD ↓ | nuScenes · OmniDreams → OmniNWM-fast (4 steps) | **559.50 → 165.96 (−70.3%)** |
| Refined novel views | 1 GPU | **29.0 Hz** |
| Joint occupancy and LiDAR | 1 GPU | **90.6 Hz** |

The rates describe separate stages. With all three video modalities decoded, the paper reports 23.5 FPS at two steps and 15.9 FPS at four steps. The local recordings play at 12 FPS by default.

## Releases

- [x] **v0.1** · [Paper](https://arxiv.org/abs/2612.46525), [project page](https://omninwm-fast.pages.dev/), [pretrained weights](https://huggingface.co/Arlolo0/omninwm-fast/tree/main) and [Drive Studio Replay](demo/README.md)
- [x] **v0.2** · [Two- and four-step RGB, depth and semantic generation](#generate-video)
- [ ] **v0.3** · Joint occupancy and LiDAR prediction
- [ ] **v0.4** · Streaming 4D reconstruction and novel-view refinement
- [ ] **v1.0** · Live driving and multi-GPU deployment
- [ ] Training and evaluation tools

## License

The code is available under the [Apache License 2.0](LICENSE).
