# Warehouse capture

Run the launcher from the repository root with
`bash capture/warehouse/run-preview.sh [options]` on an allocated GPU node.
The Python helpers in this folder stay together so their sibling imports work
both on the host and inside the container.

This folder contains the initial static-scene capture workflow:

- `capture_warehouse.py` loads the warehouse and saves a preview, sweep, or route
  dataset with exact camera metadata.
- `run-preview.sh` connects the capture script to the external Isaac Sim runtime
  and dataset storage.

## Camera sweep diagnostic

`capture_carpet()` is an optional six-view position sweep: three candidate XY
locations, each looking forward and backward along Y. It loads the scene once
and reuses one camera/render product. Candidates are not collision checked and
lighting is unchanged, so all-black results can still indicate lighting problems.

Select it with `--mode carpet` when invoking the preview launcher. For a cheaper
first diagnostic, use `--width 640 --height 360 --render-passes 4 --subframes 4
--samples-per-pixel 16` as well. These reduce image quality and do not substitute
for final dataset render settings. Simulator runs belong on allocated GPU nodes.

Each numbered experiment contains six `view_*.png` images with matching poses and
brightness statistics in `transforms.json`. `preview.png` is a labeled contact
sheet, **not a training image**; the JSON frames reference the individual images.
The experiment log also lists each view and its brightness metrics. Near-black
fraction is the fraction of pixels whose maximum RGB channel is at most 3/255;
it flags dark output but does not certify camera clearance or image quality.

## Outputs

### Inventory-based route planning

The shared candidate route is checked into this repository at
`capture/warehouse/routes/aislev1.json` (about 227 KiB). It uses the
NVIDIA full warehouse scene referenced by `projects/warehouse.usda`; it still
requires pilot review and is not collision certified.

From the repository root, use it on an allocated GPU node with:

```bash
bash capture/warehouse/run-preview.sh --mode route \
  --route-file /capture/warehouse/routes/aislev1.json
```

The launcher mounts `capture/` read-only at `/capture` inside Isaac Sim, so the
route argument above is the container path, not a host filesystem path.
Captured images and a per-run copy of the route still go to the external
`datasets/warehouse/preview-NNNN/` directory. The original dataset-side route
is retained, but this repository copy is the shared version.

`plan_route.py` reads an existing scene inventory without Isaac Sim. It infers
parallel shelf bands, selects aisle gaps, and connects alternating aisle endpoints
using a four-neighbor grid search. It requires floor support and excludes projected
obstacle bounds from 0.2 scene units above the floor through camera height plus
0.25, expanded by a clearance margin. Obstacle bounds are conservative and may
block usable passages; unsupported/disconnected routes fail rather than jumping
through obstacles. This is not collision certification or guaranteed coverage.

The planner writes `route.json` and a browser-viewable `route.svg` into a new
external directory. All distances are scene units: the wrapper's physical scale
has not been verified. The default station spacing is at most 0.75 scene units
along the grid path; each station looks forward and 40 degrees left/right.
Actual overlap and image quality need visual review.

Capture selects the JSON with `--mode route --route-file /datasets/.../route.json`.
It defaults to a **12-image pilot**, not the entire warehouse. `--max-views 0`
explicitly selects the full route only after pilot review. Lighting and source
geometry are unchanged. The usual numbered experiment folder and Markdown log
still apply; `route.json` records the plan and `transforms.json` records
the captured frames. Contact sheets show only the first 24 images, but every
individual capture is saved. Separate held-out evaluation viewpoints and broader
height/viewpoint coverage still need planning before method comparisons.

### Route dataset and demo video

Route mode now saves selected dataset views first, then renders a separate demo
sequence in the same loaded warehouse. The default remains **12 dataset views**
(four stations, each looking forward/left/right). This is a pilot, not a complete
warehouse reconstruction dataset. Dataset images have no labels baked into them;
motion blur is disabled. `transforms.json` contains per-image poses and shared
intrinsics in the documented OpenGL convention, not COLMAP files.

```text
preview-NNNN/
├── images/                 # Original-resolution, sharp dataset PNGs
├── transforms.json         # References images/, never demo frames
├── route.json              # Full proposed route; frames identify captured subset
├── preview.png             # First 24 dataset images as a labeled grid
├── demo_frames/            # Separate, labeled low-resolution animation frames
├── demo_poses.json          # Animation poses and timestamps, separate from training
├── demo_status.json         # Rendering/encoding result
├── demo.mp4                # Created by host ffmpeg if available
├── encoding.log            # ffmpeg messages
└── terminal.log
```

`demo_video.py` follows the original route's grid edges between dataset stations
instead of drawing straight shortcuts through shelves. It eases motion between
stations and interpolates yaw/pitch for the side-to-side turns. The geometric
path still has grid corners; it is not a continuous-curvature robot trajectory.
Dataset and video endpoints match, but the demo is a separately rendered replay,
not a recording of simulator wall-clock time. The timeline stays paused and the
scene/lighting remain unchanged.

Demo defaults: 640 pixels wide with the dataset aspect ratio, 12 FPS playback,
2 scene units/second, 0.4 seconds per 40-degree turn, 2 render passes with 2
subframes each. Every video frame requires GPU rendering; playback duration is
not rendering duration. A 600-frame safety cap fails the demo rather than silently
truncating it. Set `--demo-max-frames` deliberately for longer routes, or use
`--no-demo` for dataset-only capture. Dataset resolution and sampling options
remain independent of the demo's dimensions/pass budget.

After the simulator exits, `run_experiment.py` invokes **host ffmpeg** to produce
MP4 video. It detects available codecs, preferring H.264 (`libx264`, CRF 20) and
falling back to native MPEG-4 Part 2 (`mpeg4`, quality 3). Only codec-appropriate
options are passed: MPEG-4 never receives `-crf`. If an advertised encoder fails,
the next supported choice is attempted automatically; selected codec and attempt
results are recorded in `demo_status.json` and `encoding.log`.
For route runs with a demo, `run-preview.sh` automatically configures a
child-shell wrapper that loads `gcc/12.3.0` then `ffmpeg/7.1-jm6ru4w` on PACE.
It uses the same codec-discovery helper before capture and during encoding. The
module loads happen only in encoder child processes, not in the simulator's
parent shell; no blanket module purge or manual glibc swaps are performed. Existing
inherited module conflicts can still cause setup to fail; their diagnostics are
shown rather than claiming a working encoder. No packages are installed.

`FFMPEG_COMPILER_MODULE` and `FFMPEG_MODULE` override the module names if the
cluster's stack changes. `FFMPEG` may instead specify a working executable and
bypasses module setup. Other capture modes and `--no-demo` skip encoder setup.
Dataset and
demo completion are logged separately: missing ffmpeg or failed video rendering
does not remove dataset files, but the overall run reports failure. Saved video
frames are retained so an encoding failure can be retried without rendering:

```bash
bash capture/warehouse/run-encode.sh ../datasets/warehouse/preview-NNNN
```

The retry launcher loads the same encoder modules automatically in isolation.
It requires a compute allocation, but not a GPU, and accepts a path from any
working directory. Direct `encode_demo.py` use still works with an already
configured FFmpeg environment. Each encoding attempt uses its own temporary file;
only a successful attempt becomes `demo.mp4`. Older `demo.encoding.mp4` leftovers
are left untouched and do not block retries. An existing `demo.mp4` is never
overwritten. Render failures require
investigation and a new run, not merely encoding partial frames. All rendering is
for allocated GPU compute nodes; this code has not been GPU-validated by the agent.

### Top-down layout mode

`--mode map` renders an orthographic overhead layout using the existing numbered
experiment workflow. Outputs in that experiment folder:

- `topdown.png`: unannotated overhead render.
- `preview.png`: coordinate grid and numbered direction markers for carpet views 1–6.
- `transforms.json`: orthographic camera, XY map bounds, pixel mapping, scene units,
  hidden geometry, and temporary-light settings. No pinhole intrinsics are claimed.
- `scene_inventory.json`: geometry paths, bounds, and roof/ceiling name matches.
- `terminal.log`: standard experiment terminal output.

The mode hides geometry with roof/ceiling names (including ancestor names) only in
the session layer. It never saves those changes to the source warehouse. If no
candidates are found, it saves the inventory and stops; repeatable `--hide-prim`
arguments can select actual roof paths after inspection. Automatic name matching
still needs visual review: beams or unnamed ceiling geometry may remain visible.

A temporary dome light illuminates the roofless map, not the normal dataset views.
`--map-light-intensity 0` disables it. Grid spacing defaults to 5 scene units and
can be adjusted with `--map-grid`. Coordinates intentionally use scene units rather
than claiming meters before scale has been verified. This image is a planning
visualization, not a collision-checked occupancy/free-space map.

Results live outside the repository in the sibling dataset directory:

```text
datasets/warehouse/
├── experiments.md          # Experiment numbers, settings, results, and notes
└── preview-0001/           # Automatically numbered; one folder per run
    ├── preview.png         # Rendered RGB image
    ├── transforms.json     # Camera intrinsics, pose, scene bounds, and units
    └── terminal.log        # Full terminal output, including shutdown errors
```

The default camera is an interior candidate at `(-3, 0, 1.7)`, looking toward
`(-3, 10, 1.7)` in scene units. Its XY position is based on the camera-sampling
region in [NVIDIA's older full-warehouse example](https://github.com/NVIDIA-AI-IOT/robot_freespace_seg_Isaac_TAO/blob/main/IsaacSim/replicator/warehouse_freespace.py).
This is not a collision-checked pose for our asset version, and the height and
scene scale still need verification. Inspect the preview for lighting and
shelving/wall occlusion before using it for a dataset. Explicit camera coordinates
can override it; overview framing remains available as a separate view mode.
Rendering uses path tracing with denoising, 1280 × 720 output, and adjustable
sampling settings. Capture-camera edits do not modify the saved scene.

`run_experiment.py` supervises the container from a separate process. It reserves
numbered folders and appends Markdown log entries even if Isaac Sim crashes during
shutdown. Failed attempts keep their number and terminal log. Output folders are
assigned automatically by the launcher; existing previews are not overwritten.
Each result includes a visual-review notes placeholder. Files saved successfully
are recorded separately from the container's exit status.

The metadata uses an OpenGL camera-to-world convention: +X right, +Y up, and
−Z forward. This is a single-view preview export, not COLMAP output or a complete
Gaussian-splatting training dataset.

Keep generated data outside Git; only a chosen small preview belongs in the
repository's `samples/` folder.
