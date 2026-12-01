#!/usr/bin/env python3
"""Render a warehouse preview or a small camera-position sweep."""

import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="/workspace/warehouse.usda")
    parser.add_argument("--mode", choices=("preview", "carpet", "map", "route"), default="preview")
    parser.add_argument("--route-file", help="Route JSON inside container, produced by plan_route.py")
    parser.add_argument("--max-views", type=int, default=12,
                        help="Route mode: pilot image limit; 0 captures the full route")
    parser.add_argument("--no-demo", action="store_true", help="Route mode: dataset only, skip demo")
    parser.add_argument("--demo-fps", type=int, default=12)
    parser.add_argument("--demo-width", type=int, default=640)
    parser.add_argument("--demo-speed", type=float, default=2.0, help="Scene units per second, not verified meters")
    parser.add_argument("--demo-turn-seconds", type=float, default=0.4, help="Seconds per 40-degree turn")
    parser.add_argument("--demo-max-frames", type=int, default=600, help="Safety cap; fail demo rather than silently truncate")
    parser.add_argument("--demo-render-passes", type=int, default=2)
    parser.add_argument("--demo-subframes", type=int, default=2)
    parser.add_argument("--hide-prim", action="append", default=[],
                        help="Map only: explicit roof/ceiling prim path to hide (repeatable)")
    parser.add_argument("--map-grid", type=float, default=5.0, help="Map grid spacing in scene units")
    parser.add_argument("--map-light-intensity", type=float, default=1000.0,
                        help="Temporary map dome-light intensity; 0 disables it")
    parser.add_argument(
        "--output", default=None,
        help="Output directory inside the container (default: external dataset storage)",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--view", choices=("interior", "overview"), default="interior")
    parser.add_argument("--render-passes", type=int, default=16)
    parser.add_argument("--subframes", type=int, default=8)
    parser.add_argument("--samples-per-pixel", type=int, default=64)
    parser.add_argument("--eye", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--focal-length", type=float, default=24.0, help="Millimeters")
    parser.add_argument("--load-timeout", type=float, default=300.0)
    args = parser.parse_args()
    if args.mode == "route" and not args.route_file:
        parser.error("Route mode requires --route-file.")
    if args.max_views < 0:
        parser.error("--max-views must be nonnegative.")
    if min(args.demo_fps, args.demo_width, args.demo_speed, args.demo_turn_seconds,
           args.demo_max_frames, args.demo_render_passes, args.demo_subframes) <= 0:
        parser.error("All demo dimensions, timing, and render limits must be positive.")
    if args.mode == "route" and args.eye is not None:
        parser.error("Route mode supplies camera poses; omit --eye/--target.")
    if (args.eye is None) != (args.target is None):
        parser.error("Supply both --eye and --target, or neither.")
    if args.mode == "carpet" and (args.eye is not None or args.view == "overview"):
        parser.error("Carpet mode supplies its own interior candidate poses; omit --eye/--target/--view overview.")
    if args.mode == "map" and args.eye is not None:
        parser.error("Map mode computes its own overhead camera; omit --eye/--target.")
    if args.map_grid <= 0 or args.map_light_intensity < 0:
        parser.error("Map grid must be positive and light intensity nonnegative.")
    if args.hide_prim and args.mode != "map":
        parser.error("--hide-prim is only used by map mode.")
    if min(args.width, args.height, args.focal_length, args.load_timeout,
           args.render_passes, args.subframes, args.samples_per_pixel) <= 0:
        parser.error("Image dimensions, focal length, and timeout must be positive.")
    return args


def capture_route(args, app):
    """Capture a pilot or the complete preplanned route with existing run logging."""
    route = json.loads(Path(args.route_file).read_text())
    poses = route.get("poses", [])
    if not poses:
        raise ValueError("Route contains no camera poses.")
    for pose in poses:
        for name in ("eye", "target"):
            values = pose.get(name, [])
            if len(values) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                raise ValueError(f"Invalid route {name}: {values}")
        if pose["eye"] == pose["target"] or pose["eye"][:2] == pose["target"][:2]:
            raise ValueError("Route camera needs a nonvertical, nonzero direction.")
        if not isinstance(pose.get("label"), str) or not all(c.isalnum() or c in "_-" for c in pose["label"]):
            raise ValueError("Route labels must contain only letters, numbers, underscores, or hyphens.")
    selected = poses[:args.max_views] if args.max_views else poses
    print(f"[capture] Route pilot: {len(selected)}/{len(poses)} views; inspect before full collection.", flush=True)
    capture(args, app, camera_poses=selected)
    # Keep the exact planned path with the capture; the frame list identifies
    # which poses were actually rendered, especially for limited pilot runs.
    (Path(args.output) / "route.json").write_text(json.dumps(route, indent=2) + "\n")
    if not args.no_demo:
        try:
            from demo_video import render_demo
            render_demo(args, app, route, selected)
        except Exception:
            # Dataset metadata and images are already committed. The supervisor
            # records the separate demo failure without discarding those files.
            print("[demo] FAILED; dataset preserved", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stderr.flush()


def capture_map(args, app):
    """Render an annotated roofless layout; not a collision/free-space map."""
    import re
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image, ImageDraw
    from pxr import Gf, Usd, UsdGeom, UsdLux

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("preview.png", "topdown.png", "transforms.json", "scene_inventory.json")):
        raise FileExistsError("Map output already exists; use a fresh experiment folder.")
    context = omni.usd.get_context()
    print(f"[capture] Loading map scene: {args.scene}", flush=True)
    if not context.open_stage(args.scene):
        raise RuntimeError(f"Could not open scene: {args.scene}")
    deadline = time.monotonic() + args.load_timeout
    while True:
        app.update()
        if context.get_stage_loading_status()[2] == 0:
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Map scene loading timed out.")
    stage = context.get_stage()
    if stage is None or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise RuntimeError("Map mode requires a loaded Z-up warehouse.")
    app.reset_render_settings()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    low, high = list(bounds.GetMin()), list(bounds.GetMax())
    if bounds.IsEmpty() or not all(math.isfinite(v) for v in low + high):
        raise RuntimeError("Warehouse has no finite geometry bounds.")

    # Match roof/ceiling names on geometry or its ancestors, never a generic
    # 'building'/'warehouse' parent that would also hide shelves and floor.
    candidates, inventory = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        names, ancestor = [], prim
        while ancestor and not ancestor.IsPseudoRoot():
            names.append(ancestor.GetName())
            ancestor = ancestor.GetParent()
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        match = any(re.search(r"roof|ceiling", name, re.IGNORECASE) for name in names)
        path = str(prim.GetPath())
        inventory.append({"path": path, "roof_name_match": match,
                          "min": list(box.GetMin()), "max": list(box.GetMax())})
        if match:
            candidates.append(path)
    hidden = list(dict.fromkeys(args.hide_prim or candidates))
    report = {"meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
              "bounds": {"min": low, "max": high},
              "automatic_roof_candidates": candidates, "requested_hidden_prims": hidden,
              "geometry": inventory}
    (output / "scene_inventory.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not hidden:
        raise RuntimeError("No named roof/ceiling geometry found. Inspect scene_inventory.json, then rerun with --hide-prim /actual/roof/path.")

    stage.SetEditTarget(stage.GetSessionLayer())
    for path in hidden:
        prim = stage.GetPrimAtPath(path)
        if path == "/" or not prim.IsValid() or not prim.IsA(UsdGeom.Imageable):
            raise ValueError(f"Not a hideable scene prim: {path}")
        UsdGeom.Imageable(prim).MakeInvisible()
        print(f"[capture] Map hides (session only): {path}", flush=True)

    center = bounds.GetMidpoint()
    span_x, span_y = high[0] - low[0], high[1] - low[1]
    if min(span_x, span_y) <= 0:
        raise RuntimeError("Map needs nonzero XY scene extent.")
    map_height = max(span_y, span_x * args.height / args.width) * 1.1
    map_width = map_height * args.width / args.height
    xmin, xmax = center[0] - map_width / 2, center[0] + map_width / 2
    ymin, ymax = center[1] - map_height / 2, center[1] + map_height / 2
    eye = Gf.Vec3d(center[0], center[1], high[2] + max(span_x, span_y))
    target = Gf.Vec3d(center[0], center[1], low[2])
    matrix = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 1, 0)).GetInverse()
    camera_path = "/CaptureMapCamera"
    if stage.GetPrimAtPath(camera_path).IsValid():
        raise RuntimeError(f"Scene already contains {camera_path}")
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
    # USD apertures are in tenths of a scene unit for orthographic cameras.
    camera.GetHorizontalApertureAttr().Set(map_width * 10)
    camera.GetVerticalApertureAttr().Set(map_height * 10)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, (eye[2] - low[2]) * 2))
    camera.AddTransformOp().Set(matrix)
    if args.map_light_intensity:
        light_path = "/CaptureMapDiagnosticLight"
        if stage.GetPrimAtPath(light_path).IsValid():
            raise RuntimeError(f"Scene already contains {light_path}")
        light = UsdLux.DomeLight.Define(stage, light_path)
        light.CreateIntensityAttr(args.map_light_intensity)
    for _ in range(8):
        app.update()
    product = rep.create.render_product(camera_path, (args.width, args.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    try:
        # Discard an initialization frame before the requested map render passes.
        rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
        for index in range(args.render_passes):
            print(f"[capture] Map render pass {index + 1}/{args.render_passes}", flush=True)
            rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
        pixels = np.asarray(rgb.get_data())
        if pixels.ndim != 3 or pixels.shape[:2] != (args.height, args.width) or pixels.shape[2] < 3:
            raise RuntimeError(f"Invalid map RGB shape: {pixels.shape}")
        image = Image.fromarray(pixels[:, :, :3].astype(np.uint8))
        image.save(output / "topdown.png")
    finally:
        rgb.detach([product])
        product.destroy()

    draw = ImageDraw.Draw(image)
    def pixel(x, y):
        return ((x - xmin) / map_width * args.width,
                (ymax - y) / map_height * args.height)

    if max(map_width, map_height) / args.map_grid > 200:
        raise ValueError("Map grid too dense; increase --map-grid.")
    for axis, start, stop in (("x", xmin, xmax), ("y", ymin, ymax)):
        for tick in range(math.ceil(start / args.map_grid), math.floor(stop / args.map_grid) + 1):
            value = tick * args.map_grid
            if axis == "x":
                x, _ = pixel(value, 0)
                draw.line((x, 0, x, args.height - 1), fill=(85, 160, 180))
                draw.text((x + 2, 28), f"X={value:g}", fill="cyan", stroke_width=1, stroke_fill="black")
            else:
                _, y = pixel(0, value)
                draw.line((0, y, args.width - 1, y), fill=(85, 160, 180))
                draw.text((2, y + 2), f"Y={value:g}", fill="cyan", stroke_width=1, stroke_fill="black")
    markers = []
    for number, (x, y) in enumerate(((-3, 0), (-3, 8), (-12, 0))):
        for offset, sign in enumerate((1, -1)):
            label = number * 2 + offset + 1
            px, py = pixel(x, y)
            endpoint = pixel(x, y + sign * args.map_grid * 0.6)
            draw.line((px, py, *endpoint), fill="yellow", width=3)
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill="red")
            draw.text((endpoint[0] + 5, endpoint[1]), str(label), fill="yellow", stroke_width=1, stroke_fill="black")
            markers.append({"view": label, "eye": [x, y, 1.7], "target": [x, y + sign * 10, 1.7]})
    draw.rectangle((0, 0, args.width, 22), fill="black")
    draw.text((5, 5), "TOP DOWN | +X right, +Y up | scene units (scale unverified) | yellow: views 1-6", fill="white")
    image.save(output / "preview.png")
    metadata = {
        "scene": args.scene, "capture_settings": vars(args), "renderer": "PathTracing",
        "camera_model": "ORTHOGRAPHIC", "preview_kind": "annotated_map",
        "w": args.width, "h": args.height, "eye": list(eye), "target": list(target),
        "stage_up_axis": "Z", "meters_per_unit": report["meters_per_unit"],
        "hidden_prims": hidden, "diagnostic_light_intensity": args.map_light_intensity,
        "scene_bounds": report["bounds"], "map_bounds_xy": [xmin, ymin, xmax, ymax],
        "pixel_mapping": "u=(x-xmin)/map_width*w; v=(ymax-y)/map_height*h; continuous image-edge coordinates",
        "orthographic_width": map_width, "orthographic_height": map_height,
        "grid_spacing_scene_units": args.map_grid, "candidate_camera_markers": markers,
        "pose_convention": "OpenGL camera-to-world; column vectors",
        "expected_frame_count": 1,
        "frames": [{"file_path": "topdown.png", "eye": list(eye), "target": list(target),
                    "transform_matrix": [[float(matrix[j][i]) for j in range(4)] for i in range(4)]}],
        "warning": "Visualization only, not an occupancy map; roof hiding is name-based and scale is unverified.",
    }
    (output / "transforms.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[capture] Saved {output / 'topdown.png'} and {output / 'preview.png'}", flush=True)


def capture_carpet(args, app):
    """Try six candidate views without restarting Isaac Sim or reloading the scene.

    These coordinates are hypotheses, not collision-checked free-space positions.
    The first two XY locations are in the older NVIDIA example's sampling region;
    the third probes another part of the warehouse. All heights are scene units.
    """
    poses = []
    for name, x, y in (("aisle_start", -3, 0), ("aisle_middle", -3, 8), ("cross_aisle", -12, 0)):
        for direction, offset in (("forward", 10), ("backward", -10)):
            poses.append({
                "label": f"{name}_{direction}",
                "eye": [x, y, 1.7],
                "target": [x, y + offset, 1.7],
            })
    capture(args, app, camera_poses=poses)


def capture(args, app, camera_poses=None):
    print("[capture] Importing rendering libraries", flush=True)
    # Isaac/Omniverse imports must happen after SimulationApp starts.
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image, ImageDraw
    from pxr import Gf, Usd, UsdGeom

    output = Path(args.output).resolve()
    print(f"[capture] Output directory: {output}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    image_path = output / "preview.png"
    metadata_path = output / "transforms.json"
    if image_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Preview already exists in {output}; choose a new --output.")
    if camera_poses is not None and any(output.glob("view_*.png")):
        raise FileExistsError(f"Partial sweep already exists in {output}; choose a new --output.")

    context = omni.usd.get_context()
    print(f"[capture] Loading scene: {args.scene}", flush=True)
    if not context.open_stage(args.scene):
        raise RuntimeError(f"Could not open scene: {args.scene}")
    deadline = time.monotonic() + args.load_timeout
    while True:
        app.update()
        if context.get_stage_loading_status()[2] == 0:
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Scene loading timed out. Check asset URLs/network access.")
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Scene loading finished without an active USD stage.")
    print("[capture] Scene loaded; computing geometry bounds", flush=True)
    app.reset_render_settings()
    up_axis = UsdGeom.GetStageUpAxis(stage)
    up = Gf.Vec3d(0, 0, 1) if up_axis == UsdGeom.Tokens.z else Gf.Vec3d(0, 1, 0)
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    ).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    minimum, maximum = list(bounds.GetMin()), list(bounds.GetMax())
    print(f"[capture] Bounds: min={minimum}, max={maximum}", flush=True)

    if camera_poses is not None:
        if up_axis != UsdGeom.Tokens.z:
            raise ValueError("Carpet candidates require a Z-up warehouse.")
        eye = Gf.Vec3d(*camera_poses[0]["eye"])
        target = Gf.Vec3d(*camera_poses[0]["target"])
        print(f"[capture] Camera sweep: {len(camera_poses)} unverified candidate views", flush=True)
    elif args.eye is None and args.view == "interior":
        if up_axis != UsdGeom.Tokens.z:
            raise ValueError("The interior preset requires a Z-up warehouse; supply --eye and --target.")
        # XY lies in the camera-sampling region of NVIDIA's older full-warehouse
        # example, not a collision-checked pose for our asset version:
        # https://github.com/NVIDIA-AI-IOT/robot_freespace_seg_Isaac_TAO/blob/main/IsaacSim/replicator/warehouse_freespace.py
        # Height is a proposed value in scene units; stage scale still needs validation.
        eye = Gf.Vec3d(-3, 0, 1.7)
        target = Gf.Vec3d(-3, 10, 1.7)
        print("[capture] Using revised interior candidate; verify lighting, scale, and clearance.", flush=True)
    elif args.eye is None:
        if bounds.IsEmpty() or not all(math.isfinite(v) for v in minimum + maximum):
            raise RuntimeError("Scene has no finite geometry bounds; check asset loading.")
        center = bounds.GetMidpoint()
        radius = max(bounds.GetSize().GetLength() / 2, 1.0)
        # Conservative overview, not an aisle route or collision-checked pose.
        horizontal_fov = 2 * math.atan(36.0 / (2 * args.focal_length))
        vertical_fov = 2 * math.atan(36.0 * args.height / args.width / (2 * args.focal_length))
        distance = 1.15 * radius / math.sin(min(horizontal_fov, vertical_fov) / 2)
        direction = Gf.Vec3d(1, -1, 0.8) if up_axis == UsdGeom.Tokens.z else Gf.Vec3d(1, 0.8, -1)
        eye = center + direction.GetNormalized() * distance
        target = center
        print("Using automatic overview. A roof/wall may hide the interior; inspect preview.png.", flush=True)
    else:
        eye, target = Gf.Vec3d(*args.eye), Gf.Vec3d(*args.target)
    forward = target - eye
    if forward.GetLength() < 1e-8 or Gf.Cross(forward, up).GetLength() < 1e-8:
        raise ValueError("Camera direction must be nonzero and not parallel to the stage up axis.")

    # Session-layer edits keep the saved warehouse file untouched.
    print(f"[capture] Creating camera: eye={list(eye)}, target={list(target)}", flush=True)
    stage.SetEditTarget(stage.GetSessionLayer())
    camera_path = "/CapturePreviewCamera"
    if stage.GetPrimAtPath(camera_path).IsValid():
        raise RuntimeError(f"Scene already contains {camera_path}; choose another camera path.")
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.GetProjectionAttr().Set(UsdGeom.Tokens.perspective)
    camera.GetFocalLengthAttr().Set(args.focal_length)
    camera.GetHorizontalApertureAttr().Set(36.0)
    camera.GetVerticalApertureAttr().Set(36.0 * args.height / args.width)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100000.0))
    camera_to_world = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
    transform_op = camera.AddTransformOp()
    transform_op.Set(camera_to_world)

    product = rep.create.render_product(camera_path, (args.width, args.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    frames = []
    sweep = camera_poses is not None
    poses = camera_poses or [{"label": "preview", "eye": list(eye), "target": list(target)}]
    # Fixed thumbnail sizes keep the contact sheet small regardless of capture resolution.
    thumbnail_width = 384
    thumbnail_height = round(thumbnail_width * args.height / args.width)
    tile_height = thumbnail_height + 40
    sheet_limit = 24
    sheet = Image.new("RGB", (thumbnail_width * 3, tile_height * math.ceil(min(len(poses), sheet_limit) / 3))) if sweep else None
    if args.mode == "route":
        (output / "images").mkdir(exist_ok=False)
        # Static collection should not accumulate any motion blur between poses.
        import carb.settings
        carb.settings.get_settings().set("/rtx/post/motionblur/enabled", False)
    try:
        if args.mode == "route":
            print("[capture] Discarding two initialization frames before route collection", flush=True)
            for _ in range(2):
                rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
        for view_index, pose in enumerate(poses, start=1):
            view_eye, view_target = Gf.Vec3d(*pose["eye"]), Gf.Vec3d(*pose["target"])
            camera_to_world = Gf.Matrix4d().SetLookAt(view_eye, view_target, up).GetInverse()
            transform_op.Set(camera_to_world)
            # Let USD/Hydra consume the pose change before requesting a fresh frame.
            app.update()
            print(f"[capture] View {view_index}/{len(poses)}: {pose['label']}; eye={pose['eye']}; target={pose['target']}", flush=True)
            # Timeline stays paused; every pose gets the same settling/render budget.
            for index in range(args.render_passes):
                print(f"[capture] Rendering pass {index + 1}/{args.render_passes}", flush=True)
                rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
            pixels = np.asarray(rgb.get_data())
            print(f"[capture] RGB shape: {pixels.shape}", flush=True)
            if pixels.shape[:2] != (args.height, args.width) or pixels.ndim != 3 or pixels.shape[2] < 3:
                raise RuntimeError(f"Renderer returned unexpected RGB shape: {pixels.shape}")
            color = pixels[:, :, :3].astype(np.uint8)
            filename = f"view_{view_index:02d}_{pose['label']}.png" if sweep else "preview.png"
            if args.mode == "route":
                filename = f"images/{filename}"
            image = Image.fromarray(color)
            image.save(output / filename)
            # Brightness metrics are diagnostic flags, not proof of a valid view.
            mean = float(color.mean())
            near_black = float(np.mean(np.max(color, axis=2) <= 3))
            frames.append({
                "file_path": filename,
                "label": pose["label"],
                "eye": pose["eye"],
                "target": pose["target"],
                "mean_rgb_0_255": mean,
                "near_black_fraction": near_black,
                # Gf uses row vectors; the JSON uses column vectors.
                "transform_matrix": [[float(camera_to_world[j][i]) for j in range(4)] for i in range(4)],
            })
            print(f"[capture] Saved {filename}; mean={mean:.2f}; near-black={near_black:.1%}", flush=True)
            if sheet is not None and view_index <= sheet_limit:
                left = ((view_index - 1) % 3) * thumbnail_width
                top = ((view_index - 1) // 3) * tile_height
                thumbnail = image.resize((thumbnail_width, thumbnail_height))
                sheet.paste(thumbnail, (left, top))
                draw = ImageDraw.Draw(sheet)
                draw.text((left + 4, top + thumbnail_height + 2), f"{view_index:02d}: {pose['label']}", fill="white")
                draw.text((left + 4, top + thumbnail_height + 18), f"mean={mean:.2f}, near-black={near_black:.1%}", fill="white")
                # Keep a partial contact sheet if a later view fails.
                sheet.save(image_path)
    finally:
        rgb.detach([product])
        product.destroy()

    fx = args.width * args.focal_length / 36.0
    fy = args.height * args.focal_length / (36.0 * args.height / args.width)
    metadata = {
        "scene": args.scene,
        "capture_settings": vars(args),
        "renderer": "PathTracing",
        "eye": list(eye),
        "target": list(target),
        "w": args.width,
        "h": args.height,
        "fl_x": fx,
        "fl_y": fy,
        "cx": args.width / 2.0,
        "cy": args.height / 2.0,
        "camera_angle_x": 2 * math.atan(args.width / (2 * fx)),
        "camera_model": "PINHOLE",
        "pose_convention": "OpenGL camera-to-world: +X right, +Y up, -Z forward; column vectors",
        "stage_up_axis": str(up_axis),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "scene_bounds": {"min": minimum, "max": maximum},
        "preview_kind": "contact_sheet" if sweep else "single_view",
        "contact_sheet_frame_limit": sheet_limit if sweep else None,
        "expected_frame_count": len(poses),
        "frames": frames,
    }
    print(f"[capture] Saving camera metadata: {metadata_path}", flush=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {image_path}\nSaved {metadata_path}", flush=True)


def main():
    args = parse_args()
    if args.output is None:
        raise ValueError("Use run-preview.sh for numbered experiment output, or supply --output explicitly.")
    from isaacsim import SimulationApp

    # Avoid full extension teardown, which has segfaulted after successful saves.
    # Print/flush failures before close(); the external experiment supervisor also
    # checks failure markers and output files because fast shutdown may exit with 0.
    app = SimulationApp({
        "headless": True, "width": args.width, "height": args.height,
        "fast_shutdown": True,
        "renderer": "PathTracing",
        "anti_aliasing": 0,
        "samples_per_pixel_per_frame": args.samples_per_pixel,
        "denoiser": True,
    })
    exit_code = 0
    try:
        if args.mode == "route":
            capture_route(args, app)
        elif args.mode == "map":
            capture_map(args, app)
        elif args.mode == "carpet":
            capture_carpet(args, app)
        else:
            capture(args, app)
    except BaseException as error:
        exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
        print("[capture] FAILED; traceback follows:", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        print("[capture] Closing Isaac Sim", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            app.close()
        except BaseException:
            exit_code = exit_code or 1
            print("[capture] Shutdown also failed:", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stderr.flush()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
