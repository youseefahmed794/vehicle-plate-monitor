# Vehicle Plate Monitor

A project for local CPU vehicle/plate-box detection on images and
videos you supply. No model, dataset, database, camera account, credential,
or original Git history is included. First-party source is licensed under
**AGPL-3.0-only**; see [LICENSE](LICENSE). Third-party dependencies retain their
own notices and terms.

The supported demo uses explicit arguments. It does not require either example
configuration, a `config.py`, OCR, a database, cameras or Telegram. Retained
tracking/OCR/live-monitoring modules are experimental reference source; live
monitoring is disabled at its public entry point.

## Install

Use Linux and Python 3.12 to match the validated runtime (package syntax requires
Python 3.10+; other versions/platforms are not certified). From this export root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'setuptools>=77' wheel
python -m pip install ./plate_recognition
vehicle-detect --help
vehicle-detect --version
```

Installation may download Python packages. Detection itself performs no network
requests or automatic model downloads. For an environment with the exact direct
runtime versions already provisioned, the local offline installation route is:

```bash
python -m pip install --no-index --no-deps --no-build-isolation ./plate_recognition
```

That route requires setuptools and wheel already installed. The direct versions
are Torch 2.14.1 (tested CPU build `2.14.1+cpu`), torchvision 0.29.1 (tested CPU
build `0.29.1+cpu`), Ultralytics 8.4.182, NumPy 2.5.2 and OpenCV 5.0.0.93. Normal
package indexes may choose other Torch build variants; use the appropriate
[official PyTorch CPU installation instructions](https://pytorch.org/get-started/locally/)
when provisioning. Inference explicitly uses CPU. These are validated direct
versions, not a complete transitive lock. The offline local wheel installation
was checked in a separate validation environment using already installed runtime
packages; a fresh internet dependency resolution was not certified.

## Run with files you supply

First obtain trusted, licensed, local `.pt` detection weights and an image or
video you have permission to process. Nothing is downloaded on your behalf.
Do not load untrusted serialized weights. Use absolute local file paths:

```bash
vehicle-detect --model /absolute/path/to/your-vehicle-model.pt \
  --source /absolute/path/to/your-video.mp4 \
  --output-dir /absolute/path/to/your-new-results --max-frames 30
```

Replace the source with a `.png`, `.jpg`, `.jpeg` or `.bmp` image for one image.
Videos support `.mp4`, `.avi`, `.mov` and `.mkv`, subject to local codec support.
Vehicle mode assumes COCO class IDs 2, 3, 5 and 7. For a compatible plate detection
model use `--kind plate`, which applies no class filter. It draws plate boxes;
it does not read text. The old command `plate-recognize` is an alias for the same
demo; it no longer starts a private-configuration menu.

`python -m plate_recognition` and `python -m plate_recognition.demo` expose the
same arguments after installation. Without installation, from this export root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=plate_recognition python -m plate_recognition.demo \
  --model /absolute/path/to/your-model.pt --source /absolute/path/to/your-image.png \
  --output-dir /absolute/path/to/your-new-results
```

`--frame-scale 0.5` halves each dimension; `--confidence` defaults to 0.25 and
`--image-size` to 640. Missing models/inputs and camera/URL sources are rejected.
Every run creates a unique output directory containing `annotated.png` or
`annotated.mp4` and `summary.json`. Saved media is reopened before success is
reported; videos are decoded fully and checked for frame count, dimensions and
finite positive FPS before completion. A nonfinite/invalid rate or empty
saved frame is an output-verification failure, not a successful summary.
A process killed during execution can leave an incomplete output; never
assume that an existing file means completion.

Counts are per-frame box observations, not unique vehicles or accuracy scores.
The demo disables sockets, subprocesses, SQLite, automatic dependency installation
and writes outside its designated output root. Python audit hooks are defense in
depth, not an OS sandbox, and cannot make untrusted weights safe. Output media
is private by default and ignored by Git.

## Checks and scope

Dependency-free output-integrity checks (mocked decoder/writer and no model):

```bash
python3.12 -I -B -m unittest discover -s tests -p test_output_integrity.py -v
```

These are control-flow tests for ordinary local media output, not real codec,
model, OCR, performance or identity-recognition validation.

```bash
python -m pip install pytest==7.4.4
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  YOLO_CONFIG_DIR=/tmp/vehicle-detection-test-settings \
  python -m pytest -p no:cacheprovider tests plate_recognition/tests
```

Tests use synthetic inputs and temporary databases; they never need excluded
configuration or original data. Synthetic model substitutes verify control flow,
not inference accuracy. An additional local CPU smoke check exercised real
user-supplied weights on synthetic image/video inputs, and installed entry points
were checked outside the source checkout. No OCR accuracy, live camera,
notification, GPU, throughput or full parking-identity accuracy claim is made.

See [plate component notes](plate_recognition/README.md),
[legacy monitor status](intrusion_monitor/README.md),
[attribution](CREDITS.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## License, attribution and excluded assets

Copyright (C) 2026 youseefahmed794. First-party source in this repository is
licensed under **GNU Affero General Public License version 3 only**
(SPDX: `AGPL-3.0-only`), with no warranty. See [LICENSE](LICENSE) for the complete
terms and [third-party notices](THIRD_PARTY_NOTICES.md) for dependency terms.

Created and maintained by [youseefahmed794](https://github.com/youseefahmed794).
Third-party dependencies retain their own licenses.

This repository publishes application source and an explicitly licensed public
[portfolio demonstration](portfolio/night-traffic/README.md). It contains no
vendored dependencies, model weights, training assets, private media or databases. The licensing review
covers the source integration with the inspected dependencies, not redistribution
of their compiled wheels or external assets. Users must obtain appropriate
rights for the weights and media they supply. If you distribute modified software
or offer a modified network service, comply with AGPLv3's corresponding-source
requirements. Source for this release is available in this repository.
