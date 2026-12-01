"""Encode existing demo frames on the host; never imports or launches Isaac Sim."""

import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import tempfile


def encoder_command():
    wrapper = os.environ.get("FFMPEG_WRAPPER") if not os.environ.get("FFMPEG") else None
    if wrapper:
        if not Path(wrapper).is_file():
            raise RuntimeError(f"Missing FFmpeg module wrapper: {wrapper}")
        return ["bash", wrapper]
    encoder = shutil.which(os.environ.get("FFMPEG", "ffmpeg"))
    if not encoder:
        raise RuntimeError("Host ffmpeg unavailable. Use capture/warehouse/run-encode.sh to load PACE modules and retry saved frames; no re-render needed.")
    return [encoder]


def available_codecs(command, log=None):
    result = subprocess.run([*command, "-hide_banner", "-encoders"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", timeout=60)
    if log is not None:
        log.write(result.stdout + result.stderr)
        log.flush()
    if result.returncode != 0:
        raise RuntimeError(f"Cannot query FFmpeg encoders (exit {result.returncode}): {result.stderr[-2000:]}")
    names = set()
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and len(fields[0]) == 6 and fields[0].startswith("V"):
            names.add(fields[1])
    # Native MPEG-4 Part 2 also fits an MP4 container. It does not use CRF,
    # need external x264 libraries, or consume a GPU for hardware encoding.
    candidates = [("libx264", ["-crf", "20"]), ("mpeg4", ["-q:v", "3"])]
    choices = [(name, options) for name, options in candidates if name in names]
    if not choices:
        raise RuntimeError("FFmpeg provides neither libx264 nor native mpeg4 video encoding. Frames preserved; use a different FFmpeg build.")
    return choices


def encode_demo(folder):
    folder = Path(folder)
    status_path = folder / "demo_status.json"
    status = {"state": "encoding_failed"}
    try:
        status = json.loads(status_path.read_text())
        if status.get("state") != "frames_ready":
            return status
        count = status["expected_frames"]
        if count < 1 or status["rendered_frames"] != count:
            raise ValueError("Demo frames incomplete; dataset files are unaffected.")
        for index in range(count):
            if (folder / "demo_frames" / f"frame_{index:06d}.png").stat().st_size == 0:
                raise ValueError(f"Empty demo frame {index}")
        executable = encoder_command()
        destination = folder / "demo.mp4"
        if destination.exists():
            raise FileExistsError("Refusing to overwrite an existing demo.mp4.")
        attempts = []
        selected_codec = None
        with (folder / "encoding.log").open("a") as stream:
            choices = available_codecs(executable, stream)
            # Use only our own temporary files. Leftovers from older runs are
            # left untouched and cannot prevent a retry with the fixed encoder.
            with tempfile.TemporaryDirectory(prefix=".demo-encoding-", dir=folder) as scratch:
                for codec, quality_options in choices:
                    temporary = Path(scratch) / f"{codec}.mp4"
                    command = [*executable, "-nostdin", "-n", "-loglevel", "warning", "-framerate", str(status["fps"]),
                               "-start_number", "0", "-i", str(folder / "demo_frames" / "frame_%06d.png"),
                               "-frames:v", str(count), "-an", "-c:v", codec, *quality_options,
                               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                               "-movflags", "+faststart", str(temporary)]
                    stream.write(f"\nEncoding attempt ({codec}): {shlex.join(command)}\n")
                    stream.flush()
                    print(f"[video] Encoding demo with {codec}", flush=True)
                    try:
                        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
                        attempts.append({"codec": codec, "exit_code": result.returncode})
                        if result.returncode == 0 and temporary.is_file() and temporary.stat().st_size > 0:
                            temporary.rename(destination)
                            selected_codec = codec
                            break
                    except subprocess.TimeoutExpired:
                        attempts.append({"codec": codec, "error": "encoding timed out"})
                    print(f"[video] {codec} failed; trying the next supported codec if available", flush=True)
        status["encoding_attempts"] = attempts
        if selected_codec is None:
            raise RuntimeError(f"All supported encoding attempts failed: {attempts}. See encoding.log; frames retained.")
        status.update(state="complete", codec=selected_codec, video="demo.mp4", duration_seconds=count / status["fps"])
        status.pop("error", None)
    except Exception as error:
        status.update(state="encoding_failed", error=str(error))
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    return status


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--check", action="store_true", help="Check available codecs without rendering or encoding")
    args = parser.parse_args()
    if args.check:
        try:
            codecs = available_codecs(encoder_command())
            print("Host FFmpeg supports: " + ", ".join(name for name, _ in codecs))
        except Exception as error:
            parser.exit(1, f"Video encoder check failed: {error}\n")
        parser.exit(0)
    if args.folder is None:
        parser.error("Provide an existing experiment folder, or --check.")
    # Explicit retry only for an encoding error; never pretend partially rendered
    # video frames constitute a complete sequence.
    path = args.folder / "demo_status.json"
    status = json.loads(path.read_text())
    if status.get("state") == "encoding_failed":
        status["state"] = "frames_ready"
        path.write_text(json.dumps(status, indent=2) + "\n")
    result = encode_demo(args.folder)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result.get("state") == "complete" else 1)
