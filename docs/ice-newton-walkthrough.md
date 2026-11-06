# Train and view a Cartpole policy on ICE

Cartpole is a small place to see the whole learning loop: start many copies of a simulation,
train a policy, then watch what it learned. ICE does the computing. You can bring home an MP4 or
watch the policy through a browser while the job is running. This walkthrough uses Newton physics
and Isaac Lab 3.0.

The container, 500-iteration run, MP4 recording, and SSH tunnel were tested on ICE. The Open
OnDemand desktop route below is another way to reach a compute node; it still needs a live test.

## 1. Log in to ICE

Connect to the campus network or [Georgia Tech VPN][vpn]. On your computer, open a terminal and
replace `YOUR_USERNAME` with your Georgia Tech username:

```bash
ssh YOUR_USERNAME@login-ice.pace.gatech.edu
```

Enter your Georgia Tech password when prompted. The ICE [SSH guide][ice-ssh] has more on login.

## 2. Request a GPU compute node

The login node is shared. Ask Slurm for a GPU compute node before starting training:

```bash
srun --gres=gpu:1 --constraint=cuda13 --cpus-per-task=4 --mem=32G --time=02:00:00 --pty bash
hostname -s
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

Keep the hostname printed by `hostname -s`; the browser tunnel will need it later. ICE chooses
the Slurm partition. The `cuda13` constraint selects a compatible NVIDIA GPU, and Isaac Lab 3.0
needs a Linux driver of at least `580.65.06` for this training stack.

## 3. Get the Isaac Lab container

On the compute node, download the prebuilt Isaac Lab image. [Apptainer][apptainer] runs its
Ubuntu 24.04 userspace on ICE's RHEL 9 host, where a native Python install hits a wheel
compatibility problem. Isaac Lab is already in the image.

```bash
export APPTAINER_CACHEDIR="$HOME/scratch/.apptainer-cache"
export APPTAINER_TMPDIR="$TMPDIR"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$APPTAINER_CACHEDIR" "$HOME/scratch/isaaclab-home" "$HOME/scratch/isaaclab-logs"
apptainer pull "$HOME/scratch/isaac-lab-3.0.0-kitless.sif" \
  docker://nvcr.io/nvidia/isaac-lab:3.0.0-kitless
```

The download can take several minutes. The `.sif` stays in scratch for later jobs, so you only
need to pull it once. Run the three `export` commands again when you start a new shell.

## 4. Train the policy

This command runs 16 Cartpoles in parallel on the compute node. RSL-RL updates the balancing
policy, while `physics=newton_mjwarp` selects Newton as the simulator.

```bash
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-home:/home/isaaclab" \
  --bind "$HOME/scratch/isaaclab-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab \
  "$HOME/scratch/isaac-lab-3.0.0-kitless.sif" \
  isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct \
  --num_envs 16 --max_iterations 500 physics=newton_mjwarp
```

When training finishes, the shell prompt returns. Look for a checkpoint:

```bash
find "$HOME/scratch/isaaclab-logs" -type f -name 'model_*.pt'
```

Training metrics are in `~/scratch/isaaclab-logs/rsl_rl/`. Five iterations are enough to test the
setup; the pole may still fall immediately. The 500-iteration run gives the policy time to learn.
Look at the reward and replay rather than assuming that the iteration count means success.

## 5. Record a replay video

The simplest way to see the policy is to record it. On the GPU node, replay the latest checkpoint
for 200 steps with Newton GL. The renderer writes an MP4 under the run's `videos/play/` directory
without opening a window. The image does not include MoviePy, so `uv run --with` supplies that
video dependency for this command. See Isaac Lab's [recording guide][record-video] for more
options.

```bash
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-home:/home/isaaclab" \
  --bind "$HOME/scratch/isaaclab-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab \
  "$HOME/scratch/isaac-lab-3.0.0-kitless.sif" \
  env HEADLESS=1 uv run --no-sync --with 'moviepy==1.0.3' isaaclab play \
  --rl_library rsl_rl --task Isaac-Cartpole-Direct --checkpoint latest \
  --num_envs 1 --viz newton_gl --video --video_length 200 \
  physics=newton_mjwarp
```

The first recording downloads MoviePy into the cache in scratch. Playback ends after the clip is
captured. Find it with:

```bash
find "$HOME/scratch/isaaclab-logs" -type f -name '*.mp4'
```

Copy the MP4 with the `scp` command at the end of this guide and open it on your computer. You
can stop here if a video is enough. This recording command produced an MP4 on ICE; if Newton GL
cannot create a headless graphics context on another GPU, try an A40 or L40S node.

## 6. Replay the policy on ICE

For a live view, keep the GPU job running and start Isaac Lab's Viser viewer on its compute node:

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-home:/home/isaaclab" \
  --bind "$HOME/scratch/isaaclab-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab \
  "$HOME/scratch/isaac-lab-3.0.0-kitless.sif" \
  isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct \
  --checkpoint latest --num_envs 1 --viz viser physics=newton_mjwarp
```

Leave Viser running. [`--checkpoint latest`][quickstart] loads the newest compatible Cartpole
checkpoint. [Viser][visualization] normally listens on port `8080` and prints a URL. At this
point, `localhost` in that URL means the compute node.

## 7. Open the viewer on your computer

Open a **second terminal on your computer**, while still on campus or the VPN. Replace
`COMPUTE_HOSTNAME` with the hostname from step 2 and `YOUR_USERNAME` with your username:

```bash
ssh -N -L 8080:COMPUTE_HOSTNAME:8080 YOUR_USERNAME@login-ice.pace.gatech.edu
```

Keep the tunnel terminal open and visit <http://localhost:8080> on your computer. You should see
the Cartpole moving under the policy. The view disappears when the GPU job ends. When finished,
press `Ctrl+C` in the viewer and tunnel terminals, then `exit` the compute node shell to release
the allocation.

If SSH prints `connect failed: Connection refused`, check the terminal running `isaaclab play`.
Viser should still be listening on port `8080`. Check `hostname -s` in that same GPU job too; an
older hostname may point to a node with no viewer. The `ssh -N` terminal normally stays quiet
while the browser is open.

## Use Open OnDemand instead

Open OnDemand gives you a browser-based desktop on a compute node. It starts its own Slurm job,
so the desktop replaces the `srun` step above. Your image and logs are still in the same scratch
directory.

### 1. Launch a GPU desktop

Connect to the campus network or VPN, then open [ICE Open OnDemand][ondemand]. Select
**Interactive Apps → Interactive Desktop**. In its request form:

1. Leave **Quality of Service** at **Default (none)**.
2. Under **Node Type**, choose **NVIDIA GPU, first available with CUDA 13 drivers**. This is the
   recommended choice because ICE can route you to an available compatible GPU.
3. Request **1 node**, **4 cores per node**, **8 GB memory per core**, and **2 hours**.
4. Launch the session. When it starts, open it from **My Interactive Sessions**.

If you want a specific GPU, ICE's node features also show CUDA 13 for
**A100 40GB**, **A100 80GB**, **A40**, **L40S**, **H100 HGX**, **H200 HGX**, and
**RTX Pro 6000 Blackwell**. **NVIDIA GPU, Hopper, first available** selects an H100 or H200.
These choices can run this Newton walkthrough; the verified training run used an H100.
A100 and H100 lack RT cores, but Newton training and the Viser viewer do not need them.

Choose a CUDA 13 NVIDIA option for this image. **CPU only**, **AMD GPU, MI210**, and
**NVIDIA GPU, V100 16GB** do not meet that requirement. The **CUDA 12 or 13** and
**Quadro RTX 6000** choices may put the job on a CUDA 12 node.

The desktop has its own GPU allocation. An earlier `srun` job remains separate.

### 2. Prepare the container inside the desktop

Open a terminal **inside the remote desktop** and check the GPU:

```bash
hostname -s
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

Check that the desktop has a CUDA 13 NVIDIA GPU and a Linux driver at least `580.65.06`. The
SSH run worked on an H100. If the desktop received an incompatible node, end that session and
request a compatible one. The `if` block below reuses an image already in scratch:

```bash
export APPTAINER_CACHEDIR="$HOME/scratch/.apptainer-cache"
export APPTAINER_TMPDIR="${TMPDIR:-$HOME/scratch/.apptainer-tmp}"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" \
  "$HOME/scratch/isaaclab-home" "$HOME/scratch/isaaclab-logs"
IMAGE="$HOME/scratch/isaac-lab-3.0.0-kitless.sif"
if [ ! -f "$IMAGE" ]; then
  apptainer pull "$IMAGE" docker://nvcr.io/nvidia/isaac-lab:3.0.0-kitless
fi
```

### 3. Train or reuse a checkpoint

If you trained Cartpole through SSH, its checkpoint is already in scratch. Otherwise, train from
the desktop terminal:

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-home:/home/isaaclab" \
  --bind "$HOME/scratch/isaaclab-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct \
  --num_envs 16 --max_iterations 500 physics=newton_mjwarp
```

Check that a checkpoint exists:

```bash
find "$HOME/scratch/isaaclab-logs" -type f -name 'model_*.pt'
```

You can also record an MP4 from this terminal with the command in **Record a replay video**
above, then copy it to your computer.

### 4. View the policy in the desktop browser

In the desktop terminal, start Viser and leave it running:

```bash
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-home:/home/isaaclab" \
  --bind "$HOME/scratch/isaaclab-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab "$IMAGE" \
  isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-Direct \
  --checkpoint latest --num_envs 1 --viz viser physics=newton_mjwarp
```

Open a browser **inside the remote desktop** and visit <http://localhost:8080>. From that
browser, `localhost` is the desktop's compute node. When finished, stop Viser with `Ctrl+C` and
end the desktop session from **My Interactive Sessions** to release the GPU. This desktop route
has not yet been tested on ICE.

## Copy results to your computer

To copy one video, use the path printed by `find`. Run `scp` **on your computer**:

```bash
scp YOUR_USERNAME@login-ice.pace.gatech.edu:/absolute/path/to/clip.mp4 ~/Downloads/
```

To keep checkpoints and training metrics too, copy the full log directory:

```bash
scp -r YOUR_USERNAME@login-ice.pace.gatech.edu:scratch/isaaclab-logs ~/Downloads/
```

ICE login and compute nodes share scratch, so you can copy results after the GPU job ends. A
`.pt` checkpoint holds policy weights; replaying it requires Isaac Lab and a compatible
simulator. ICE scratch is cleaned under its [storage policy][ice-storage]. Copy anything you
want to keep.

[vpn]: https://vpn.gatech.edu/
[ice-ssh]: https://gatech.service-now.com/home?id=kb_article_view&sysparm_article=KB0042100
[ice-storage]: https://gatech.service-now.com/home?id=kb_article_view&sysparm_article=KB0042094
[apptainer]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html
[quickstart]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/quickstart.html
[visualization]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/visualization.html
[record-video]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/record_video.html
[ondemand]: https://ondemand-ice.pace.gatech.edu/pun/sys/dashboard/batch_connect/sys/bc_desktop_rh9/session_contexts/new
