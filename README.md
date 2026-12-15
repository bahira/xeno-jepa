# xeno-jepa

Experimental XENO components for JEPA-style predictors and world-memory research. The repository includes a Python two-layer predictor, a native C BF16 linear-projection primitive, and a separate native XPv4 world-memory engine.

## Architecture

- **`core/xeno_jepa.h` + `core/xeno_jepa.c`**: native BF16-input / FP32-weight linear projection with AVX2 and scalar fallback; this is a projection primitive, not a complete JEPA network.
- **`xeno_jepa/__init__.py`**: PyTorch `nn.Module` (`XenoJepaPredictor`) with a Python packed-BF16 inference path and `sigreg_loss`. It does not call the native C primitive.

## Implementation status

- **Python predictor:** implemented in `xeno_jepa/__init__.py` and exercised by the Python CI job.
- **Native C projection primitive:** implemented in `core/xeno_jepa.c`. It provides a BF16-input / FP32-weight linear projection and a two-layer inference forward path with bias and GELU, with AVX2 and scalar implementations. It does not implement training, native SIGReg, or Python-to-C dispatch.
- **Native XPv4 world-memory engine:** implemented in `core/xeno_xpv4_world.h` and covered by the native world-engine CI job.

The native projection is checked against an independent scalar oracle in `tests/test_jepa_native.c`, in scalar and AVX2 builds, and under ASan/UBSan. No end-to-end JEPA performance claim is made.

## Current contracts

1. **Python BF16 roundtrip**: `pack_bf16_xeno` and `unpack_bf16_xeno` are intended to preserve BF16 bit patterns; exercise them with the Python tests.
2. **Python predictor**: the implemented `nn.Module` uses PyTorch linear layers and an optional packed-weight inference path. It does not dispatch to native C today.
3. **Native XPv4 world memory**: tested separately by the C99/AVX2 world-engine suite.
4. **Native C inference**: a two-layer BF16-input / FP32-weight forward path with GELU is available and oracle-tested. Native SIGReg, training/gradients, and Python-to-C dispatch are not implemented.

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

Run the repository CI locally with the same commands used by the GitHub Actions workflow. The native projection test can be built with `cc -std=c99 -O2 -Wall -Wextra -Werror core/xeno_jepa.c tests/test_jepa_native.c -lm -o test_jepa && ./test_jepa`; add `-mavx2` to exercise the vectorized path. The native two-layer inference path is covered by the same oracle test. Native SIGReg, training/gradients, and Python-to-C dispatch remain future work.
