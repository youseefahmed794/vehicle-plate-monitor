# Vehicle detection: night traffic

**Personal project demonstration — not client work.**

Actual CPU inference with the existing supported demo and the official COCO
pretrained Ultralytics YOLO11n model. This is a software demonstration on
attributed third-party footage; the project author did not film the scene.

- [Annotated MP4](vehicle-demo.mp4): 15.5 seconds, 372 frames at 24 FPS.
- [Screenshot 1](screenshot-01.jpg): frame 144, 6.0 seconds (zero-based).
- [Screenshot 2](screenshot-02.jpg): frame 180, 7.5 seconds (zero-based).
- [Actual unchanged summary](summary.json).
- [Model origin and SHA-256](model-provenance.json).

## Footage attribution and publication permission

“Cars Passing by at Night” by **Maximilian Schönherr**, 3 January 2024,
Cologne, Germany. Source and original download:
https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm

Published by its creator as own work under **CC BY-SA 4.0**:
https://creativecommons.org/licenses/by-sa/4.0/
The source permits sharing and adaptation, including commercially, subject to
attribution, indication of changes and ShareAlike. The annotated video and the
two extracted images here are distributed under **CC BY-SA 4.0**. Retain the
embedded attribution/footer and this source/license credit when posting on Fiverr
or elsewhere. No endorsement by the footage creator is claimed.

Original file SHA-1 (matched to Commons metadata):
`5d72933f921bcd3dda2a16ba73405deaead8a2fe`.
The source is public street footage, not private CCTV. Sampled review showed no
readable face or number plate at the delivered resolution; this is not a legal
clearance certification for every possible use.

Changes: decoded the complete original video, resized every frame from 3840×2160
to 1280×720, removed audio by writing video frames only, encoded a local MP4 at
24 FPS, ran the detector, then appended a 120-pixel attribution/title footer.
The final MP4 is MPEG-4 Part 2 (`mp4v`), 1280×840 at 24 FPS, without audio.
JPGs are taken from frames of that same annotated run with the same footer.
No detections were manually added, removed or substituted.

## Reproduction

Source commit: `4e887970159b732998fdd4efefa671fb95a51333` in
https://github.com/youseefahmed794/vehicle-plate-monitor

Obtain the original from the Commons source page and official model from
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
Keep both local. The model SHA-256 is recorded in `model-provenance.json`.

Prepare `input.mp4` using OpenCV: read the original with `VideoCapture`, decode
all frames in order, resize each to `(1280,720)` with `cv2.resize` defaults, and
write with `VideoWriter`, fourcc `mp4v`, FPS from the source (24.0). This run
processed the complete 372-frame clip, starting at 0 seconds, without trimming
or temporal resampling. From the repository root, run:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=plate_recognition \
python -m plate_recognition.demo \
  --model "$MODEL_FILE" --source "$PREPARED_INPUT" --output-dir "$RESULTS_DIR" \
  --kind vehicle --confidence 0.25 --image-size 640 --frame-scale 1
```

All three variables must be absolute local paths; the output must be a dedicated
new directory. CPU is explicit in the supported implementation. No max-frame
limit was used. The actual demo summary contains runtime versions and settings.
Append the attribution/title footer after inference; this does not change model
boxes or the original summary. Extract the two stills at the indices above.

## Validation and limits

Both the original demo output (1280×720) and final presentation MP4 (1280×840)
were fully decoded: 372 frames, 24 FPS, 15.5 seconds. Both JPGs were opened and
fully loaded; JSON parsed; summary bytes matched the demo output. The JPGs and
sampled frames were visually reviewed. Hashes are in `verification.json`.

The model reported 1,008 per-frame box observations. These repeatedly include
the same vehicles and are **not unique-vehicle counts or accuracy measurements**.
Night scenes, motion blur and headlights can cause missed detections and wrong
class assignments. This sample demonstrates detection boxes only: no OCR,
custom training, identity tracking, accuracy benchmark, real-time claim or
production-readiness claim. Model runs need not be bit-identical across systems.

First-party application source remains AGPL-3.0-only; model terms are documented
by Ultralytics. Third-party footage and derivative MP4/JPG media retain the
separate CC BY-SA 4.0 license above. This does not relicense the application.
No original footage, model weights, credentials or private paths are published.
