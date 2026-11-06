# Explore a reconstructed scene with Nova Carter

The Galileo reconstruction looks like a place a robot could drive through. Its Gaussian splats
provide the appearance; Carter still needs navigation data and collision geometry to move through
it. NVIDIA's example puts those pieces together. This guide gets that example running, then
points to the places you can change it.

The example uses a preconfigured Carter navigation asset. For policy training in a NuRec scene,
see the [COMPASS and NuRec guide][compass].

## Before you start

1. Follow the [ICE getting-started guide](../README.md) for campus or VPN access and SSH login.
2. Get **full Isaac Sim 6.2** on an RTX-capable GPU. The [drone guide's RTX setup][drone-rtx]
   shows how to request an ICE RTX Pro 6000 Blackwell, L40S, or A40 and pull the full Isaac Lab
   image through Apptainer. NVIDIA's [installation guide][install] covers other machines. The
   H100 image in the [Cartpole walkthrough](ice-newton-walkthrough.md) has no Isaac Sim renderer.
3. Check scratch space with `pace-quota`. ICE gives you 300 GB of scratch and 30 GB of home
   storage. The entire NuRec dataset is about 80 GB; the command below downloads one scene.
4. Accept the access conditions on the [NuRec dataset page][dataset] and sign in to Hugging Face.

The full Isaac Sim GUI and renderer have not yet been tested in an ICE Apptainer job for this
repository. If you run on ICE, check that a stage renders on your RTX allocation before spending
time editing the scene.

## 1. Download the Galileo scene

Install the [Hugging Face CLI][hf-cli] on the machine that will run Isaac Sim, then authenticate
with `hf auth login`. Download Galileo's runtime particle field and occupancy map into scratch:

```bash
mkdir -p "$HOME/scratch/nurec-project"
cd "$HOME/scratch/nurec-project"
hf download nvidia/PhysicalAI-Robotics-NuRec \
  --repo-type dataset --revision main \
  nova_carter-galileo/particle_spg-runtime.usdz \
  nova_carter-galileo/occupancy_map.yaml \
  nova_carter-galileo/occupancy_map.png \
  --local-dir PhysicalAI-Robotics-NuRec
```

Check that this file exists:

```text
~/scratch/nurec-project/PhysicalAI-Robotics-NuRec/nova_carter-galileo/particle_spg-runtime.usdz
```

The `.usdz` gives the scene its appearance. The occupancy map is navigation data. Neither one
automatically turns every visible surface into a physical wall or floor. The
[dataset card][dataset] describes the available scene and mesh variants.

## 2. Run NVIDIA's Carter example

Open [NVIDIA's NuRec Carter example][nurec-example] and use the **Script Editor** version of
`nurec_carter_script_editor.py`. Set `USER_PATH` to the absolute path of the
`PhysicalAI-Robotics-NuRec` folder as seen *inside Isaac Sim*. If Isaac Sim runs in a container,
bind scratch and use the path visible there. Keep only the **Galileo** entry in `EXAMPLE_CONFIGS`;
the original script also tries to open three other scenes.

Launch Isaac Sim with the settings NVIDIA specifies for the SPG runtime asset:

```bash
./isaac-sim.sh \
  --/renderer/multiGpu/enabled=false \
  --/rtx/spg/enabled=true \
  --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true \
  --/rtx/rtpt/gaussian/skipTonemapping/enabled=false \
  --enable omni.rtx.spg
```

In Isaac Sim, open **Window → Script Editor**, paste the edited example, and run it. The script
opens Galileo, adds Carter, places a goal, and steps the simulation. Watch the viewport and look
for `Running example: 'Galileo'` and `Simulation complete` in the output.

If the scene or robot does not appear, check the dataset path and access to Isaac Sim's online
assets. Carter loads from the Isaac Sim asset root. NVIDIA also notes a [USDZ issue][nurec-example]:
adding a robot directly to a `.usdz` root stage can produce an empty red prim. In that case,
create a new `.usd` or `.usda` root stage that references the NuRec asset, then add Carter there.

## 3. Read the navigation settings

In `EXAMPLE_CONFIGS`, Galileo starts Carter at `(-2.5, 2.5, 0)` and places the goal at
`(4, 0, 0)` relative to it. `num_simulation_steps` controls how long the example runs. These
three settings are an easy way into the script: move the start, move the target, or give Carter
more time to reach it.

## 4. Inspect appearance and physics

Find the particle field, Carter, and any ground or obstacle colliders in the stage. The rendered
surfaces and the physical surfaces may differ. Look for a place where Carter seems to drive
through an object or stops short of a visible one; the stage's colliders may explain it.
NVIDIA's [mono reconstruction guide][mono] adds a separate ground plane, while its
[stereo workflow][stereo] includes mesh generation for physical interaction.

## Pick a direction after the first run

Choose one question and make a small change to the working example:

- **Where can Carter actually drive?** Change `nav_start_loc` or
  `nav_relative_target_loc` in the Galileo entry of `EXAMPLE_CONFIGS`, keeping the route within
  the visible area. Print the final robot position and its distance to the goal. If a longer
  route ends before Carter arrives, increase `num_simulation_steps`. You now have a quick way
  to test different routes and see whether the result was a navigation failure or a short run.
- **Do the visible surfaces match the physics?** Put a simple collidable cube in Carter's route
  in a new USD root stage that references Galileo. Leave the original navigation data alone.
  Set the Galileo `stage_url` in `EXAMPLE_CONFIGS` to this new `.usd` file and run the same
  route. See whether Carter avoids, hits, or passes through the cube. Then move the collider
  without changing the splat. This reveals which parts of the scene the navigation and physics
  systems actually use.
- **What would Carter's own camera see?** Follow NVIDIA's
  [camera attachment tutorial][camera-tutorial] to parent a camera under Carter's body.
  Inspect its view while the script runs. Compare the onboard view with the outside viewport,
  then try moving the camera or changing the route. This is a starting point for camera-based
  perception instead of relying only on the preconfigured navigation asset.
- **Does the setup generalize to another reconstruction?** Download one other NuRec scene, such
  as Cafe, and change the matching entry in `EXAMPLE_CONFIGS` to point to it. Begin with the
  start and target values in NVIDIA's example, then adjust them to the scene you loaded.

For aerial-robot work in a reconstructed scene, continue with the
[drone guide](ice-drone-project.md). A splat supplies visual detail; useful robot interaction
also needs geometry and sensor choices that match the question you want to explore.

## References

- [NVIDIA's NuRec Carter example][nurec-example]
- [PhysicalAI-Robotics-NuRec dataset and download instructions][dataset]
- [Gaussian splats in Omniverse][particle-fields]
- [Isaac Sim requirements][requirements]

[compass]: https://isaac-sim.github.io/IsaacLab/v3.0.0/source/policy_deployment/03_compass_with_NuRec/compass_navigation_policy_with_NuRec.html
[camera-tutorial]: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/robot_setup_tutorials/tutorial_gui_camera_sensors.html
[dataset]: https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec
[drone-rtx]: ice-drone-project.md#1-log-in-and-request-an-rtx-gpu
[hf-cli]: https://huggingface.co/docs/huggingface_hub/guides/cli
[install]: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/index.html
[mono]: https://docs.nvidia.com/nurec/robotics/neural_reconstruction_mono.html
[nurec-example]: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_nurec.html
[particle-fields]: https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html
[requirements]: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html
[stereo]: https://docs.nvidia.com/nurec/robotics/neural_reconstruction_stereo.html
