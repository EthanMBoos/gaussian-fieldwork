# Explore drone simulation and training on ICE

A quadrotor gives us a more interesting control problem than Cartpole. The first task asks it to
hold a pose using its own state. The second adds obstacles and depth sensing. This guide gets the
first policy training and replaying on ICE, then shows where to go next with the
[obstacle task][navigation-task] or a [NuRec reconstruction][nurec].

The drone tasks use **Isaac Lab 3.0 with Isaac Sim 6.2, PhysX, and RTX**. Their thruster actuator
has no Newton execution path, so the H100 image from the [Cartpole guide](ice-newton-walkthrough.md)
cannot run them. Full Isaac Sim needs a GPU with RT cores. ICE has suitable GPUs, though the wait
for one may be long. Keep the image and checkpoints in scratch so an allocation on another day
can pick up where you left off.

## 1. Log in and request an RTX GPU

Follow the [README](../README.md) to connect to campus or VPN and SSH into ICE. Run the following
on an ICE **login node**. ICE assigns the partition; do not specify one.

```bash
srun --gres=gpu:1 --constraint=gpu-rtxpro-blackwell \
  --cpus-per-task=8 --mem=64G --time=04:00:00 --pty bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

This asks for an **RTX Pro 6000 Blackwell**. If the wait is long, cancel the pending request with
`Ctrl+C` and try `--constraint=gpu-l40s` or `--constraint=gpu-a40`. ICE lists CUDA 13 drivers for
all three, and the RTX Pro 6000 is closest to NVIDIA's ideal Isaac Sim 6.2 specification. A GPU
request can sit in the queue; `squeue --me` shows your job, and
`sinfo -N -O NodeList,StateCompact,Gres,GresUsed` shows node status.

Once the job starts, check the GPU and driver. NVIDIA lists **595.58.03** as the Linux driver
for Isaac Sim 6.2. [Full Isaac Sim rendering does not support H100 or A100][requirements], which
lack RT cores.

The [ICE Open OnDemand desktop][ondemand] offers the same three GPU types under **Node Type**.
Choose **NVIDIA GPU, RTX Pro 6000 Blackwell**, **L40S**, or **A40**. The desktop starts its own
compute job, so the `srun` step above is unnecessary there. The commands below record an MP4
without a desktop window.

## 2. Prepare the full Isaac Lab image

On the compute node, pull the [full Isaac Lab `3.0.0` image][full-image]. It includes Isaac Sim.
Apptainer runs the image's Ubuntu userspace on ICE's RHEL 9 host, where a native `uv` install can
hit a Python wheel compatibility problem. The Cartpole guide's smaller `3.0.0-kitless` image
does not contain Isaac Sim.

```bash
export APPTAINER_CACHEDIR="$HOME/scratch/.apptainer-cache"
export APPTAINER_TMPDIR="${TMPDIR:-$HOME/scratch/.apptainer-tmp}"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export APPTAINERENV_ACCEPT_EULA=Y
export APPTAINERENV_PRIVACY_CONSENT=Y
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" \
  "$HOME/scratch/isaaclab-rtx-home" "$HOME/scratch/isaaclab-rtx-kit-cache" \
  "$HOME/scratch/isaaclab-rtx-logs"
IMAGE="$HOME/scratch/isaac-lab-3.0.0.sif"
if [ ! -f "$IMAGE" ]; then
  apptainer pull "$IMAGE" docker://nvcr.io/nvidia/isaac-lab:3.0.0
fi
```

The image is large, so check `pace-quota` before pulling it. ICE gives each student 300 GB of
scratch, which is [not backed up][ice-storage]. The `.sif` and caches remain there for later
jobs. The binds below keep Isaac Sim's user data and Kit shader cache across runs.

First, check that the Isaac Lab command starts inside the image:

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-rtx-home:/root" \
  --bind "$HOME/scratch/isaaclab-rtx-kit-cache:/isaac-sim/kit/cache" \
  --bind "$HOME/scratch/isaaclab-rtx-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  isaaclab --help
```

This checks the CLI. The training run below will also exercise Isaac Sim, PhysX, and access to
NVIDIA's online robot assets. The compute node needs outbound HTTPS for those assets.

## 3. Train the position-control baseline

The shipped `IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1` task maps the drone's state to
four propeller thrusts. Its target is a pose near the origin, with no obstacles. Start with five
iterations to see whether the simulation and trainer run together:

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-rtx-home:/root" \
  --bind "$HOME/scratch/isaaclab-rtx-kit-cache:/isaac-sim/kit/cache" \
  --bind "$HOME/scratch/isaaclab-rtx-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1 \
  --num_envs 64 --max_iterations 5
```

Five iterations will barely change the policy. The shipped RSL-RL config allows 1,500 iterations
and saves a checkpoint every 50. Try 500 for a first look at learning, then use the reward and
replay to decide whether it needs longer. If memory is tight, lower `--num_envs`. Ask Slurm for
enough time before starting a longer run.

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-rtx-home:/root" \
  --bind "$HOME/scratch/isaaclab-rtx-kit-cache:/isaac-sim/kit/cache" \
  --bind "$HOME/scratch/isaaclab-rtx-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1 \
  --num_envs 64 --max_iterations 500
```

Find the saved checkpoints:

```bash
find "$HOME/scratch/isaaclab-rtx-logs" -type f -name 'model_*.pt'
```

Look under `isaaclab-rtx-logs/rsl_rl/arl_robot_1_track_position_state_based/` for the run. The
five-iteration check may end before the first checkpoint is due.

## 4. Record the drone with the RTX renderer

Now put a picture to the training numbers. This command loads the latest checkpoint in one
environment and records it through Isaac Sim's offscreen Kit/RTX renderer. `--video` enables the
cameras needed for headless capture. `uv run --with` supplies MoviePy for the MP4, as in the
tested Cartpole workflow.

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-rtx-home:/root" \
  --bind "$HOME/scratch/isaaclab-rtx-kit-cache:/isaac-sim/kit/cache" \
  --bind "$HOME/scratch/isaaclab-rtx-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  uv run --no-sync --with 'moviepy==1.0.3' isaaclab play \
  --rl_library rsl_rl --task IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1 \
  --checkpoint latest --num_envs 1 --viz kit --headless --video --video_length 300
```

The first render may spend several minutes compiling shaders. Find the MP4 with:

```bash
find "$HOME/scratch/isaaclab-rtx-logs" -type f -name '*.mp4'
```

On **your computer**, replace the username and path below with your own and copy the clip:

```bash
scp YOUR_USERNAME@login-ice.pace.gatech.edu:/absolute/path/to/clip.mp4 ~/Downloads/
```

The MP4 is a replay of the saved policy. For a live view in an Open OnDemand desktop, use the
same `play` command with `--viz kit` and omit `--headless --video`. GUI display forwarding
through Apptainer on ICE has not yet been tested. Exit the compute shell when finished to
release the GPU; the image, logs, and MP4 remain in scratch.

## Try changing the task

The [task configuration][position-config] is the map of what the drone sees, what it can do, and
what the trainer rewards. Its action-rate penalty is `-0.05`. As a first experiment, make that
penalty stronger with a [Hydra override][hydra]. Give the run a different experiment name so
its checkpoints do not mix with the first run:

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-rtx-home:/root" \
  --bind "$HOME/scratch/isaaclab-rtx-kit-cache:/isaac-sim/kit/cache" \
  --bind "$HOME/scratch/isaaclab-rtx-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1 \
  --num_envs 64 --max_iterations 500 \
  env.rewards.action_rate_l2.weight=-0.2 \
  agent.experiment_name=arl_robot_1_action_rate_02
```

Replay a specific `model_*.pt` from each run by passing its path to `--checkpoint` in the
recording command. Inside the container, logs begin at `/workspace/isaaclab/logs`. Watch how
reward and flight change together. This task observes the drone's pose and velocity but does
**not** observe the target pose. To train it on goals that move, add a goal-relative observation
as well as changing the goal range. Isaac Lab's [task-creation guide][new-task] shows how to
register your own task. Keep its files in scratch and bind the project into the image.

## Explore 3D obstacle navigation

The position task knows its own state and has an empty scene. The shipped
`IsaacContrib-Navigation-3DObstacles-ARL-Robot-1` task adds floating obstacles and a depth
raycaster. A pretrained encoder compresses its 480 × 270 depth image; the policy requests body
velocity, and a Lee controller turns that request into motor thrust. Start with 16 environments
to check that the heavier task runs:

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-rtx-home:/root" \
  --bind "$HOME/scratch/isaaclab-rtx-kit-cache:/isaac-sim/kit/cache" \
  --bind "$HOME/scratch/isaaclab-rtx-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  isaaclab train --rl_library rsl_rl \
  --task IsaacContrib-Navigation-3DObstacles-ARL-Robot-1 \
  --num_envs 16 --max_iterations 5
```

The encoder and robot USD may download from NVIDIA's asset server. Once the short run starts
cleanly, increase the training budget and watch its replay. Use this task ID in the video command;
the position task's checkpoint has a different observation and action layout. Obstacle density,
rewards, and controller gains are all useful places to experiment.

## Bring the drone into a Gaussian scene

The [Galileo scene][galileo] offers another question: what happens when a trained drone enters a
reconstructed place? Load the scene with [NVIDIA's NuRec example][nurec] and make sure it renders
on the RTX node. Then build the drone experiment in small pieces:

1. Create a new USD root stage that references the NuRec `.usdz` as a visual layer. NVIDIA notes
   that adding a robot directly to a `.usdz` root can yield an empty prim.
2. Add the ARL drone and a **separate collision mesh or simple proxy colliders** aligned with
   floors, walls, and obstacles. Test collisions at known points. The splat itself is visual.
3. Build a new Isaac Lab task config using the shipped drone asset, thruster/controller settings,
   and your scene. If the policy uses the obstacle task's raycaster, point its ray targets at
   your **mesh** prims. An RTX camera can show the splat, but the raycaster and PhysX need
   geometric targets.
4. Try a flight in the reconstructed scene. A policy trained in the shipped task may behave
   differently when the scene, sensors, or goals change. The
   [policy inference in USD][usd-inference] guide shows another route for running a saved policy
   in a separate stage.

The shipped drone task has no switch that loads NuRec. Bringing them together means choosing
collision geometry, a coordinate frame, sensors, and goals that fit the scene. The
[NuRec Carter walkthrough](nurec-carter-project.md) is a smaller way to learn the scene first.

## Pick a direction after the first flight

The examples above open several routes. Pick one change you can test, then let what you observe
shape the next one.

- **Can the drone recover from a worse starting pose?** Start with the position task. Change
  `env.events.reset_base.params.pose_range` to widen one of the `x`, `y`, or `z` reset ranges.
  Give the run a new `agent.experiment_name`, train for the same number of iterations, and replay
  from a displaced start. The action-rate example above shows the command pattern.
- **Can it fly to a goal that changes each episode?** Copy the position task into an external
  project. Add the existing `generated_drone_commands` function from
  [drone observations][drone-observations] to `ObservationsCfg.PolicyCfg`, then widen the
  `CommandsCfg.target_pose` position ranges. The current position task cannot see its target,
  so changing the command ranges alone cannot teach goal following. Start with nearby goals
  before trying a route through obstacles.
- **How much clutter can it handle?** Start with the obstacle-navigation task. In
  [its scene config][obstacle-scene], reduce `min_num_obstacles=20` and
  `max_num_obstacles=40` to `5` and `10` in your own task copy. Train in the easier course,
  then increase the count and watch where the policy runs into trouble. This also changes how
  many obstacle prims and ray targets are created.
- **Can a trained policy fly in a reconstructed place?** Load Galileo as described above. Add
  one visible, collidable wall or floor proxy first, then place the drone and a nearby goal.
  Try inference before retraining. If the policy fails, check coordinates, collision geometry,
  and what its observations actually contain before changing the learning algorithm.

The task IDs and physics requirements come from Isaac Lab 3.0 source. The full RTX image has not
yet been run through Apptainer on ICE for this repository. The Newton Cartpole container and MP4
workflow were tested there; an ICE RTX allocation is still needed to test this path end to end.

[ice-storage]: https://gatech.service-now.com/home?id=kb_article_view&sysparm_article=KB0042094
[full-image]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html
[galileo]: nurec-carter-project.md#1-download-the-galileo-scene
[hydra]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/features/hydra.html
[drone-observations]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/drone_arl/mdp/observations.py
[navigation-task]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/drone_arl/navigation/config/arl_robot_1/__init__.py
[new-task]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/developer-tools/template_generator.html
[nurec]: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_nurec.html
[obstacle-scene]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/drone_arl/navigation/config/arl_robot_1/scenes/obstacle_scenes/obstacle_scene.py
[ondemand]: https://ondemand-ice.pace.gatech.edu/pun/sys/dashboard/batch_connect/sys/bc_desktop_rh9/session_contexts/new
[position-config]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/drone_arl/track_position_state_based/config/arl_robot_1/track_position_state_based_env_cfg.py
[position-task]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/drone_arl/track_position_state_based/config/arl_robot_1/__init__.py
[requirements]: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html
[usd-inference]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/policy_inference_in_usd.html
