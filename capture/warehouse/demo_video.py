"""Route demo rendering inside Isaac Sim; MP4 encoding runs in the host supervisor."""

import bisect
import json
import math
from pathlib import Path


def animation_frames(route, poses, fps, speed, turn_seconds, max_frames):
    """Interpolate look direction while following original grid edges, not shortcuts."""
    path = route.get("path", [])
    if not path:
        raise ValueError("Demo requires the planner's original grid path.")
    indices, last = [], 0
    for pose in poses:
        index = min(range(last, len(path)), key=lambda i: math.dist(path[i], pose["eye"]))
        if math.dist(path[index], pose["eye"]) > 1e-5:
            raise ValueError("Route pose does not lie on the original grid path; refusing a shortcut.")
        indices.append(index)
        last = index

    def angles(pose):
        delta = [b - a for a, b in zip(pose["eye"], pose["target"])]
        return math.atan2(delta[1], delta[0]), math.atan2(delta[2], math.hypot(*delta[:2]))

    jobs = [{"eye": poses[0]["eye"], "target": poses[0]["target"], "dataset_view": 1}]
    for view in range(1, len(poses)):
        segment = path[indices[view - 1]:indices[view] + 1]
        distances = [0.0]
        for a, b in zip(segment, segment[1:]):
            distances.append(distances[-1] + math.dist(a, b))
        yaw0, pitch0 = angles(poses[view - 1])
        yaw1, pitch1 = angles(poses[view])
        yaw_delta = (yaw1 - yaw0 + math.pi) % (2 * math.pi) - math.pi
        turn = max(abs(yaw_delta), abs(pitch1 - pitch0))
        duration = max(distances[-1] / speed, turn_seconds * turn / math.radians(40), 1 / fps)
        count = max(1, math.ceil(duration * fps))
        if len(jobs) + count > max_frames:
            raise ValueError(f"Demo exceeds {max_frames} frames. Use a shorter pilot or raise --demo-max-frames.")
        for frame in range(1, count + 1):
            t = frame / count
            eased = t * t * (3 - 2 * t)
            distance = distances[-1] * eased
            edge = min(max(0, bisect.bisect_right(distances, distance) - 1), max(0, len(segment) - 2))
            if len(segment) == 1:
                eye = list(segment[0])
            else:
                fraction = (distance - distances[edge]) / (distances[edge + 1] - distances[edge])
                eye = [a + (b - a) * fraction for a, b in zip(segment[edge], segment[edge + 1])]
            yaw, pitch = yaw0 + yaw_delta * eased, pitch0 + (pitch1 - pitch0) * eased
            forward = [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)]
            jobs.append({"eye": eye, "target": [a + b * 5 for a, b in zip(eye, forward)],
                         "dataset_view": view + 1})
    return jobs


def render_demo(args, app, route, poses):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image, ImageDraw
    from pxr import Gf, UsdGeom

    output = Path(args.output)
    status_path = output / "demo_status.json"
    status = {"state": "rendering", "fps": args.demo_fps, "rendered_frames": 0}
    def save_status():
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    save_status()
    try:
        jobs = animation_frames(route, poses, args.demo_fps, args.demo_speed,
                                args.demo_turn_seconds, args.demo_max_frames)
        status["expected_frames"] = len(jobs)
        status["width"] = args.demo_width
        status["height"] = round(args.demo_width * args.height / args.width)
        save_status()
        folder = output / "demo_frames"
        folder.mkdir(exist_ok=False)
        stage = omni.usd.get_context().get_stage()
        camera = UsdGeom.Camera.Get(stage, "/CapturePreviewCamera")
        if not camera:
            raise RuntimeError("Dataset camera missing before demo render.")
        transform = camera.GetOrderedXformOps()[0]
        transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*jobs[0]["eye"]),
                                             Gf.Vec3d(*jobs[0]["target"]), Gf.Vec3d(0, 0, 1)).GetInverse())
        product = rep.create.render_product(str(camera.GetPath()), (status["width"], status["height"]))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        records = []
        try:
            for _ in range(2):
                rep.orchestrator.step(rt_subframes=args.demo_subframes, pause_timeline=True)
            for index, job in enumerate(jobs):
                matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*job["eye"]), Gf.Vec3d(*job["target"]), Gf.Vec3d(0, 0, 1)).GetInverse()
                transform.Set(matrix)
                app.update()
                for _ in range(args.demo_render_passes):
                    rep.orchestrator.step(rt_subframes=args.demo_subframes, pause_timeline=True)
                pixels = np.asarray(rgb.get_data())
                if pixels.ndim != 3 or pixels.shape[:2] != (status["height"], status["width"]) or pixels.shape[2] < 3:
                    raise RuntimeError(f"Invalid demo frame shape {pixels.shape}")
                image = Image.fromarray(pixels[:, :, :3].astype(np.uint8))
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, status["width"], 22), fill="black")
                draw.text((5, 5), f"{index / args.demo_fps:.1f}s | view {job['dataset_view']}/{len(poses)} | demo only", fill="white")
                image.save(folder / f"frame_{index:06d}.png")
                records.append({**job, "frame": index, "time_seconds": index / args.demo_fps,
                                "transform_matrix": [[float(matrix[j][i]) for j in range(4)] for i in range(4)]})
                status["rendered_frames"] = index + 1
                save_status()
                print(f"[demo] Frame {index + 1}/{len(jobs)}", flush=True)
        finally:
            rgb.detach([product])
            product.destroy()
        (output / "demo_poses.json").write_text(json.dumps({"fps": args.demo_fps,
            "pose_convention": "OpenGL camera-to-world, column vectors", "frames": records}, indent=2) + "\n")
        status["state"] = "frames_ready"
        save_status()
    except Exception as error:
        status.update(state="render_failed", error=str(error))
        save_status()
        raise
