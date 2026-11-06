# Getting started with Isaac Lab on Georgia Tech ICE

ICE gives students access to GPUs that can run Isaac Lab, but the GPU is reached through a compute
job. This page gets you from your own computer to a first training run. Once that works, the
[Cartpole walkthrough](docs/ice-newton-walkthrough.md) shows how to replay the policy. The
[Nova Carter guide](docs/nurec-carter-project.md) opens a reconstructed scene, and the
[drone guide](docs/ice-drone-project.md) moves to full Isaac Sim on an ICE RTX GPU.

Start by logging in:

1. Connect to the Georgia Tech campus network or [Georgia Tech VPN][vpn].
2. Open a terminal and [connect with SSH][ssh]. Replace `YOUR_USERNAME` with your Georgia Tech
   username:

   ```bash
   ssh YOUR_USERNAME@login-ice.pace.gatech.edu
   ```

Enter your Georgia Tech password when prompted. A prompt like this means you are on an ICE login
node:

```text
[YOUR_USERNAME@login-ice-gnr-1 ~]$
```

## Which simulator does this use?

[Isaac Lab][isaac-lab] supplies the task and training workflow. [Newton and PhysX][backends]
simulate the robot's motion. This first run uses Newton: it runs headlessly on the H100 GPUs
available on ICE and does not need the Isaac Sim application. The drone and Carter guides use
full Isaac Sim for features such as RTX rendering and sensors. Those guides need a GPU with RT
cores. PhysX itself does not impose that hardware requirement; the full Isaac Sim runtime does.
Isaac Lab also has an OvPhysX backend that runs without Kit.

Physics can change how a policy behaves, particularly around contact. When you move a policy to
another backend, replay it there and check its behavior.

## Try a training job

The login node is shared, so request a compute node before starting training. ICE chooses the
Slurm partition for you:

```bash
srun --gres=gpu:1 --constraint=cuda13 --cpus-per-task=4 --mem=32G --time=02:00:00 --pty bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

The `cuda13` feature keeps this job on a compatible NVIDIA node. Isaac Lab 3.0 also needs a Linux
driver at least `580.65.06`; check the version printed by `nvidia-smi`.

On the compute node, use Isaac Lab's prebuilt Ubuntu 24.04 kitless image. A native `uv` install on
ICE's RHEL 9 nodes runs into an `omniverseclient` wheel built for a newer glibc. Keep the image,
cache, and logs in your 300 GB `~/scratch` allocation:

```bash
export APPTAINER_CACHEDIR="$HOME/scratch/.apptainer-cache"
export APPTAINER_TMPDIR="$TMPDIR"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p "$APPTAINER_CACHEDIR" "$HOME/scratch/isaaclab-home" "$HOME/scratch/isaaclab-logs"
apptainer pull "$HOME/scratch/isaac-lab-3.0.0-kitless.sif" \
  docker://nvcr.io/nvidia/isaac-lab:3.0.0-kitless
apptainer exec --nv --cleanenv \
  --home "$HOME/scratch/isaaclab-home:/home/isaaclab" \
  --bind "$HOME/scratch/isaaclab-logs:/workspace/isaaclab/logs" \
  --pwd /workspace/isaaclab \
  "$HOME/scratch/isaac-lab-3.0.0-kitless.sif" \
  isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct \
  --num_envs 16 --max_iterations 5 physics=newton_mjwarp
```

This image already contains Isaac Lab. The command above runs five iterations, enough to check
that the environment starts and the GPU can train. It is too short to judge the policy. The
[Cartpole walkthrough](docs/ice-newton-walkthrough.md) runs longer and shows the moving pole.
Training logs and checkpoints land in `~/scratch/isaaclab-logs/`. Scratch is not backed up and
older files are cleared under [ICE's storage policy][ice-storage]. This five-iteration run was
verified on an ICE GPU node.

## Copy results to your computer

After recording an MP4 with the Cartpole walkthrough, run this on **your computer**. Replace
`YOUR_USERNAME` with your Georgia Tech username:

```bash
scp -r YOUR_USERNAME@login-ice.pace.gatech.edu:scratch/isaaclab-logs ~/Downloads/
```

The directory contains checkpoints, training metrics, and recorded videos. ICE makes scratch
available from its login nodes, so you can copy the files after the GPU job ends.

[vpn]: https://vpn.gatech.edu/
[ssh]: https://gatech.service-now.com/home?id=kb_article_view&sysparm_article=KB0042100
[isaac-lab]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html
[backends]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/concepts/physics_backends.html
[ice-storage]: https://gatech.service-now.com/home?id=kb_article_view&sysparm_article=KB0042094
