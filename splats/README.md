# Gaussian splatting

Turn our warehouse photos into a 3D Gaussian splat.

- **`prep/colmap.sh`**: looks at the photos and estimates where the cameras were.
  It also creates some starting 3D points.
- **`train/splatfacto.sh`**: uses the photos, camera positions, and optional
  starting points to train the splat.

The photos stay in `../datasets/`. We do **not** copy them into this folder.
COLMAP uses a symlink (a shortcut to the original image folder).

## Run COLMAP, then train

Run these from the repository root, inside a Slurm compute allocation.
COLMAP must be available for prep; Nerfstudio must be available for training.
The scripts do not install either tool. Training needs an NVIDIA GPU.

```bash
# 1. Estimate cameras and starting points using CPU.
USE_GPU=0 bash splats/prep/colmap.sh \
  ../datasets/warehouse/preview-0010/images \
  ../datasets/warehouse/splats/preview-0010/colmap-prep-01

# 2. Train using that reconstruction, in a GPU allocation.
bash splats/train/splatfacto.sh colmap \
  ../datasets/warehouse/splats/preview-0010/colmap-prep-01 \
  ../datasets/warehouse/splats/preview-0010/colmap-run-01
```

The first path is the input; the second is a **new output folder**.
Change `preview-0010` to use another capture. If an output folder already
exists, use a new name such as `colmap-prep-02`; the scripts won't overwrite it.

Before training, check `prep.log` to see how many images COLMAP recovered
camera positions for. It may not recover all of them. If it makes several
separate reconstructions, training uses `sparse/0` by default; select another
with `COLMAP_MODEL=sparse/1`.

This COLMAP setup is for our simulator images, not photos with lens distortion.

## Or use the known simulator cameras

Isaac Sim already saved the camera positions in `transforms.json`.
This skips COLMAP and starts the splat from random points:

```bash
bash splats/train/splatfacto.sh isaac \
  ../datasets/warehouse/preview-0010 \
  ../datasets/warehouse/splats/preview-0010/isaac-run-01
```

Both modes use the same trainer, but different camera/starting-point inputs.
For a quick training test, add `--max-num-iterations 1000` to either command.

## Queue jobs and disconnect

Our local batch files live outside the repo in `~/scratch/slurm/`:

```bash
sbatch ~/scratch/slurm/prep_splat.slurm
# Wait for prep to succeed, then:
sbatch ~/scratch/slurm/train_splat.slurm
```

These default to `preview-0010`. Activate the appropriate tool environment
before submitting, or add its setup to the batch file.
Slurm logs go to `~/scratch/slurm/outputs/`.

## What gets saved?

- **COLMAP:** camera positions, a sparse point cloud, a database, and a log.
- **Splatfacto:** training checkpoints (`.ckpt`), settings (`config.yml`),
  and logs. Exporting a `.ply` is a separate step.

Generated files stay outside Git. Keep the original images available.
The scripts have passed shell checks, but real reconstruction and GPU training
still need testing.

Later, we can add LiDAR and VGGT helpers under `prep/` and reuse the training step.

## Goals / TODOs

- [ ] Run COLMAP on a warehouse capture.
- [ ] Check how many images COLMAP recovered cameras for.
- [ ] Train a first splat using COLMAP cameras and points.

