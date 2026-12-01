# Gaussian Fieldwork

Warehouse image capture in Isaac Sim for testing Gaussian splatting methods.
This repository contains the code and scene references; large datasets and
the Isaac Sim runtime live separately.

## Structure

```text
<working-directory>/
├── gaussian-fieldwork/      # This Git repository
│   ├── capture/            # Scene-specific capture workflows
│   │   ├── scripts/        # Shared environment and video encoding helpers
│   │   └── warehouse/      # Warehouse capture, launchers, route and video helpers
│   ├── projects/           # Saved USD scenes and asset references
│   ├── samples/            # A small, curated dataset preview for GitHub
│   └── scripts/            # GPU diagnostics and interactive streaming
├── datasets/               # Generated images and camera metadata; not in Git
│   └── warehouse/
│       ├── experiments.md  # Numbered experiment records and review notes
│       └── preview-0001/   # Each run gets a new number
│           ├── preview.png
│           ├── transforms.json
│           └── terminal.log
└── isaacsim/                # Container image, caches, logs, and runtime data
```

## Dataset storage

Generated captures default to the sibling `datasets/` directory, outside this
repository. The initial preview contains one image and a JSON file recording
camera intrinsics, pose, and scene metadata. It is not yet a full training dataset.

Keep full datasets outside Git. Only copy a small, representative preview into
`samples/` for sharing on GitHub. Git ignore rules exclude generated images and
output folders while allowing curated sample images.

## TODO

- [ ] Run the first warehouse preview and check the camera view.
