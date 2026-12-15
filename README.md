# xeno-jepa

Experimental XENO components for JEPA-style predictors and world-memory research. The repository includes a Python two-layer predictor, a native C BF16 two-layer JEPA forward path, and a separate native XPv4 world-memory engine.

## Architecture

- **`core/xeno_jepa.h` + `core/xeno_jepa.c`**: native BF16-input / FP32-weight linear projection and two-layer inference forward with bias and GELU, AVX2 and scalar fallback. It is inference only: no training, gradients or native SIGReg.
- **`xeno_jepa/__init__.py`**: PyTorch `nn.Module` (`XenoJepaPredictor`) with a packed-BF16 inference path, the differentiable `sigreg_loss` and the inference-only native `sigreg_loss_native`. The packed path dispatches to the native C forward when a compiler is available, and falls back to pure torch otherwise.
- **`xeno_jepa/_native.py`**: shared on-demand build of the native libraries (JEPA projection, XPv4 world engine), cached by content hash of sources, flags and compiler. Works on Windows (MinGW gcc, `.dll`) and POSIX (`cc`, `.so`).

## Implementation status

- **Python predictor:** implemented in `xeno_jepa/__init__.py` and exercised by the Python CI job.
- **Native C forward path:** implemented in `core/xeno_jepa.c`: BF16-input / FP32-weight linear projection plus a two-layer forward with bias and GELU, AVX2 and scalar. It is wired into the Python predictor's packed inference path (`XenoJepaPredictor.forward`), which quantizes activations to BF16 before the native call. Training, native SIGReg and Python-to-C gradients are not implemented.
- **Native XPv4 world-memory engine:** implemented in `core/xeno_xpv4_world.h` and covered by the native world-engine CI job. The header is vendored here: no exact upstream copy was found in the local `xpv4-*` repositories, so it is versioned with this repo and rebuilt whenever its content changes (the build cache is keyed on its hash).

The native projection and two-layer forward are checked against an independent scalar oracle in `tests/test_jepa_native.c`, in scalar and AVX2 builds, and under ASan/UBSan. No end-to-end JEPA performance claim is made.

## Current contracts

1. **Python BF16 roundtrip**: `pack_bf16_xeno` and `unpack_bf16_xeno` preserve BF16 bit patterns; the top-15 exponent LUT is sorted ascending, matching the canonical C codec.
2. **Python predictor**: the implemented `nn.Module` uses PyTorch linear layers and a packed-weight inference path that dispatches to the native C projection when available.
3. **Native XPv4 world memory**: tested separately by the C99/AVX2 world-engine suite; the Python wrapper uses the same native build when a compiler is present.
4. **Native C inference**: a two-layer BF16-input / FP32-weight forward path with GELU and a native SIGReg loss are available and oracle-tested. The native SIGReg is inference-only: training keeps the differentiable torch `sigreg_loss` (no Python-to-C gradients).

## Install

```bash
pip install -e .            # from a checkout; needs numpy and torch
pip install -e .[test]      # plus pytest
```

## Quick Integration (CleanJepa / `eb_jepa`)

```python
import torch
from xeno_jepa import XenoJepaPredictor, sigreg_loss

pred = XenoJepaPredictor(d_in=384, d_hid=192, d_out=384)
z_ctx = torch.randn(8, 384)
z_tgt = pred(z_ctx)
loss = sigreg_loss(z_tgt)
```

## Google Colab T4

Open [`notebooks/xeno_jepa_t4.ipynb`](notebooks/xeno_jepa_t4.ipynb) in Google Colab and select a T4 GPU. It runs synthetic BF16 roundtrip, Python predictor smoke checks, SIGReg finiteness, and scalar/AVX2 native projection and two-layer forward parity. It does not claim trained-model quality or a CUDA-native JEPA kernel.

## Build & Test

Run the repository CI locally with the same commands used by the GitHub Actions workflow.

POSIX (`cc`):

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror core/xeno_jepa.c tests/test_jepa_native.c -lm -o test_jepa_scalar && ./test_jepa_scalar
cc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 core/xeno_jepa.c tests/test_jepa_native.c -lm -o test_jepa_avx2 && ./test_jepa_avx2
cc -std=c99 -O2 -Wall -Wextra -mavx2 -mfma tests/test_xpv4_world.c -lm -o test_xpv4_world && ./test_xpv4_world
python tests/test_native_dispatch.py
```

Windows (MinGW gcc, PowerShell):

```powershell
New-Item -ItemType Directory -Force build | Out-Null
gcc -std=c99 -O2 -Wall -Wextra -Werror core/xeno_jepa.c tests/test_jepa_native.c -lm -o build/test_jepa_scalar.exe; .\build\test_jepa_scalar.exe
gcc -std=c99 -O2 -Wall -Wextra -Werror -mavx2 core/xeno_jepa.c tests/test_jepa_native.c -lm -o build/test_jepa_avx2.exe; .\build\test_jepa_avx2.exe
gcc -std=c99 -O2 -Wall -Wextra -mavx2 -mfma tests/test_xpv4_world.c -lm -o build/test_xpv4_world.exe; .\build\test_xpv4_world.exe
python tests/test_native_dispatch.py
```

`tests/test_native_dispatch.py` needs NumPy and PyTorch; it prints `SKIP` notes for the native checks when no C compiler is found.
