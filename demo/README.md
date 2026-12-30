# Drive Studio Replay

[OmniNWM-fast](../README.md) · [Paper](https://arxiv.org/abs/2612.46525) · [Online gallery](https://omninwm-fast.pages.dev/#demos)

From the repository root, run `python -m tools.serve` and open [127.0.0.1:8084](http://127.0.0.1:8084). Use Python 3.11 or later. To choose another port, run `python -m tools.serve --port 8085`. Stop the server with Ctrl+C.

The server reads both recordings from `demo/scenes/`. Everything runs on your computer, including the 3D viewer. No model download, GPU or network connection is needed once you have the repository.

## Try the two drives

**Day junction.** Pause near the middle of the clip. Turn **Path** off to inspect the lane markings. Drag the map to see the road from the side, then select **BEV** to follow the vehicle from above.

**Night drive.** Select **0.5×** and watch the approaching headlights. Step through the frames to compare depth boundaries, occupancy and the LiDAR returns.

## Controls

| Action | Control |
| --- | --- |
| Play or pause | Space or the playback button |
| Step backward or forward | Left or right arrow |
| Jump to a frame | Drag the timeline |
| Restart the recording | ↺ |
| Change playback speed | 0.5×, 1× or 2× |
| Toggle the projected trajectory | Path |
| Orbit or pan the map | Drag or Shift + drag |
| Zoom | Scroll or pinch |
| Look down on the route | BEV |
| Restore the tracking view | Reset |

## Reading the views

Each clip contains 33 synchronized frames. **4D Gaussian field** draws the active Gaussian centers and the route traveled so far. Dragging this panel moves the map camera.

**Novel view** and **Refined view** show the same recorded camera sweep before and after RGB refinement. The offset above the image gives the lateral displacement. Scrub to frames 9 and 25 to compare opposite sides of the sweep.

[Watch the live driving system](../assets/videos/keyboard.mp4) · [Release plan](../README.md#releases)
