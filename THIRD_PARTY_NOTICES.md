# Third-party dependencies and licensing references

Prepared from upstream license files reviewed on 20 October 2026. This export
contains project source only: no third-party dependency distributions, model
weights, training data, or media are bundled. The links below identify upstream
terms; first-party source uses [AGPL-3.0-only](LICENSE). Dependencies retain their own
licenses. No dependency source or binaries are relicensed by this notice.

## Supported CPU demo

| Dependency | Direct version exercised | Upstream terms and authorship reference |
| --- | --- | --- |
| Ultralytics | 8.4.182 | [AGPL-3.0 license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE); Ultralytics contributors |
| PyTorch | 2.14.1+cpu | [PyTorch/Caffe2 BSD-style license and contributor notices](https://github.com/pytorch/pytorch/blob/main/LICENSE); Facebook and listed contributors |
| torchvision | 0.29.1+cpu | [BSD-3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE); Soumith Chintala and contributors |
| NumPy | 2.5.2 | [BSD-3-Clause source license](https://github.com/numpy/numpy/blob/main/LICENSE.txt); NumPy Developers |
| OpenCV Python packaging | 5.0.0.93 | [MIT packaging license](https://github.com/opencv/opencv-python/blob/master/LICENSE.txt); Olli-Pekka Heinisuo and contributors |
| OpenCV library | Provided by the OpenCV wheel | [Apache-2.0](https://github.com/opencv/opencv/blob/4.x/LICENSE); OpenCV contributors |

The installed Torch and NumPy distributions declare additional licenses for
bundled components. Their top-level source licenses above do not describe every
binary component. OpenCV Python wheels also have separate
[third-party notices](https://github.com/opencv/opencv-python/blob/master/LICENSE-3RD-PARTY.txt)
for included libraries and codecs. When redistributing dependencies or binaries,
retain the complete LICENSE/NOTICE material shipped with each exact distribution
and review its bundled-component obligations. This candidate does not redistribute
those distributions, and this table is not a full transitive dependency inventory.

Ultralytics also documents an [Enterprise licensing route](https://www.ultralytics.com/license).
No Enterprise entitlement is asserted. This source-only publication uses the
AGPLv3 open-source route. The inspected Ultralytics 8.4.182 and ultralytics-thop
2.2.2 distributions declare AGPLv3 with v3-or-later classifiers; version 3 is used
for this integration. The installed ultralytics-platform 0.1.90 distribution
declares AGPL-3.0-only. These selections align with the first-party AGPL-3.0-only
grant; third-party license grants remain unchanged.

The actual installed runtime dependency closure was reviewed from distribution
metadata and license files, rather than assuming that all dependencies were MIT.
Its other reported terms include BSD, MIT/MIT-CMU, Apache-2.0, PSF-2.0, MPL-2.0,
0BSD, Zlib, CC0-1.0, BSL-1.0 and Apache-2.0 with LLVM exception. For example,
[certifi's certificate bundle is MPL-2.0](https://github.com/certifi/python-certifi/blob/master/LICENSE).
Those unmodified external components retain their original notices; no certifi
bundle or third-party code is copied into this repository. No specific
incompatibility was found for publishing this first-party Python source
integration under AGPL-3.0-only. This is not a clearance to redistribute compiled
dependency wheels: bundled libraries/codecs and corresponding-source obligations
must be addressed for any separate binary distribution.

## Experimental reference source (not installed by the demo)

| Referenced project | Upstream terms | Status |
| --- | --- | --- |
| PaddleOCR | [Apache-2.0](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE); PaddlePaddle Authors | Legacy 2.x adapter only; runtime and model bundles not included or exercised |
| PaddlePaddle | [Apache-2.0](https://github.com/PaddlePaddle/Paddle/blob/develop/LICENSE); PaddlePaddle Authors | Not required or installed by the supported demo |
| Requests | [Apache-2.0](https://github.com/psf/requests/blob/main/LICENSE); Requests contributors | Referenced only inside the disabled legacy monitor |

Code licensing does not automatically establish rights in external OCR/model
bundles, fine-tuned weights, datasets or media. None are shipped. Users must
supply trusted assets under terms allowing their intended processing and use.

## Test and build tooling

- [pytest: MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE), Holger
  Krekel and contributors. Tests exercise pytest 7.4.4.
- [setuptools: MIT](https://github.com/pypa/setuptools/blob/main/LICENSE), Python
  Packaging Authority and contributors.
- [wheel: MIT](https://github.com/pypa/wheel/blob/main/LICENSE.txt), Daniel
  Holth and contributors.

These tools are dependencies, not vendored content. Consult the license files
in their installed versions as well as these upstream references before any
binary redistribution. Upstream branch links can change; they are references
verified at the date above, not immutable checksums of the tested artifacts.

Historical project attribution and the owner-confirmed source rights are
recorded in [CREDITS.md](CREDITS.md).
