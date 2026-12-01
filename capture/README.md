# Capture workflows

Scene-specific capture code lives in its own subfolder:

- [`warehouse/`](warehouse/README.md): warehouse previews, maps, route planning,
  dataset capture, experiment logging, and demo videos.

Shared capture environment and video helpers live in `scripts/` here. The
repository's top-level GPU diagnostic and streaming scripts configure their
own runtime paths and do not depend on this folder.

From the repository root, launch warehouse capture on an allocated GPU node:

```bash
bash capture/warehouse/run-preview.sh [options]
```

Generated datasets still live outside this repository in `../datasets/`.
