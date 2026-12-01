#!/usr/bin/env python3
"""Supervise a warehouse container capture and record numbered experiments outside Git.

This process stays outside Isaac Sim, so it can record native shutdown crashes.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

from encode_demo import encode_demo


def append_log(path, text):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(text)
        stream.flush()


def reserve_preview(root):
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.name.removeprefix("preview-")) for path in root.glob("preview-*")
               if path.name.removeprefix("preview-").isdigit()]
    number = max(numbers, default=0) + 1
    while True:
        folder = root / f"preview-{number:04d}"
        try:
            # Atomic reservation: concurrent runs cannot claim the same number.
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("A container capture command is required.")
    if any(arg == "--output" or arg.startswith("--output=") for arg in command):
        parser.error("run-preview.sh numbers output folders automatically; omit --output.")

    root = Path(args.dataset_root).resolve() / "warehouse"
    folder = reserve_preview(root)
    container_output = f"/datasets/warehouse/{folder.name}"
    command = [*command, "--output", container_output]
    log_path = root / "experiments.md"
    timestamp = datetime.now(timezone.utc).isoformat()
    append_log(log_path, (
        f"\n## {folder.name} — {timestamp}\n\n"
        f"- Event: started\n- Output: `{folder.name}/`\n"
        f"- Command: `{shlex.join(command)}`\n"
    ))
    print(f"[experiment] {folder.name}\n[experiment] Output: {folder}\n"
          f"[experiment] Log: {log_path}", flush=True)

    return_code = 1
    capture_failed = False
    try:
        with (folder / "terminal.log").open("w") as terminal_log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace")
            try:
                for line in process.stdout:
                    if "[capture] FAILED" in line or "[capture] Shutdown also failed" in line:
                        capture_failed = True
                    terminal_log.write(line)
                    terminal_log.flush()
                    print(line, end="", flush=True)
                return_code = process.wait()
            finally:
                process.stdout.close()
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    except KeyboardInterrupt:
        return_code = 130
    except Exception as error:
        append_log(log_path, f"\n### {folder.name} — supervisor error\n\n- Error: {error!r}\n")
        print(f"[experiment] Supervisor failed: {error}", file=sys.stderr, flush=True)
    finally:
        saved = False
        metadata = None
        try:
            metadata = json.loads((folder / "transforms.json").read_text())
            frames = metadata.get("frames", [])
            saved = (
                (folder / "preview.png").stat().st_size > 0
                and bool(frames)
                and len(frames) == metadata.get("expected_frame_count", len(frames))
                and all((folder / frame["file_path"]).stat().st_size > 0 for frame in frames)
            )
        except (OSError, ValueError, AttributeError):
            pass
        # Kit fast shutdown can exit with 0 even while handling a capture error.
        # Keep the native exit status in the log, but return failure to the caller
        # if the capture reported an error or did not produce both output files.
        effective_code = return_code or (1 if capture_failed or not saved else 0)
        status = ("files saved" if effective_code == 0 else "files saved; capture/process/shutdown failed") if saved else "capture incomplete"
        settings = metadata.get("capture_settings", {}) if metadata else {}
        video_status = {"state": "not_requested"}
        if settings.get("mode") == "route" and not settings.get("no_demo", False):
            if (folder / "demo_status.json").is_file():
                print("[experiment] Checking demo frames / encoding MP4 on host", flush=True)
                video_status = encode_demo(folder)
            else:
                video_status = {"state": "missing", "error": "Demo did not produce a status file; see terminal.log."}
            if video_status.get("state") != "complete":
                effective_code = effective_code or 1
            print(f"[experiment] Dataset: {status}; demo: {video_status.get('state')}", flush=True)
        details = ""
        if metadata:
            details = (f"- Camera eye: `{metadata.get('eye')}`\n"
                       f"- Camera target: `{metadata.get('target')}`\n"
                       f"- Settings: `{json.dumps(metadata.get('capture_settings', {}), sort_keys=True)}`\n")
            for frame in metadata.get("frames", []):
                details += (
                    f"- View `{frame.get('file_path')}`: eye `{frame.get('eye')}`, "
                    f"target `{frame.get('target')}`, mean RGB `{frame.get('mean_rgb_0_255')}`, "
                    f"near-black fraction `{frame.get('near_black_fraction')}`\n"
                )
        append_log(log_path, (
            f"\n### {folder.name} — result\n\n- Status: {status}\n"
            f"- Process exit code: {return_code}\n"
            f"- Capture reported an error: {capture_failed}\n"
            f"- Effective run exit code: {effective_code}\n"
            f"- Dataset completion: {saved}\n"
            f"- Demo result: `{json.dumps(video_status, sort_keys=True)}`\n"
            f"- Terminal log: `{folder.name}/terminal.log`\n{details}"
            "- Visual review / notes: TODO\n"
        ))
        print(f"[experiment] {folder.name}: {status} (exit {effective_code})", flush=True)
    return effective_code if effective_code >= 0 else 128 - effective_code


if __name__ == "__main__":
    sys.exit(main())
