# Local detection component

The supported command is `vehicle-detect`; `plate-recognize` is a compatibility
alias for the same local-file demo. Both use `plate_recognition.cli:main`.
`python -m plate_recognition`, `python -m plate_recognition.demo` and
`scripts/run_detection.py` use that route too. See the [root README](../README.md)
for installation, explicit model/input arguments, offline behavior and limits.

Direct requirements in `requirements.txt` match `pyproject.toml`. OCR packages,
Telegram clients and camera credentials are not required for the demo. Model
files, input media, databases and historical demonstration assets are excluded.
The independent demo writes only to its explicit results directory and does not
open SQLite.

[config.example.py](plate_recognition/config.example.py) is a fresh nonsecret
example of building `DemoSettings` from three paths supplied by the caller.
There is no private `config.py` and no need to create one for the demo.

## Experimental reference APIs

The retained `LicensePlateDetector` and `PlateOCRProcessor` are not the public
demo path. The tracked detector requires explicit output/model settings, CPU
and preexisting trusted local `.pt` files; it creates SQLite/CSV/crop outputs.
Its video session logic includes hysteresis crossing rearming, per-clip state
reset, session-scoped late plate updates, worker draining/joining and writer
geometry checks. Matching a vehicle across changed track IDs remains unverified.

The OCR adapter requires explicit nonsecret settings and complete local PaddleOCR
2.x det/rec/cls bundles containing `inference.pdmodel` and `inference.pdiparams`.
Automatic bundle downloads are rejected. PaddleOCR/PaddlePaddle are deliberately
not installed by this package: real OCR integration and package compatibility
have not been validated in the demo runtime. No OCR setup or accuracy promise
is made. These reference APIs are for separate integration work only.

## Attribution and license

First-party source is **AGPL-3.0-only**; see [LICENSE](../LICENSE),
[credits](../CREDITS.md) and [third-party notices](../THIRD_PARTY_NOTICES.md).
Historical package author metadata remains intact. The author confirmed ownership
of the first-party work, including material associated with their former
`aitechapps` account. Dependencies retain their own terms. No model/data license
or Enterprise entitlement is included.
