# xeno-jepa

Bit-exact BF16 XENO backend and zero-materialization C99/AVX2 predictor for **I-JEPA**, **V-JEPA**, **LeJEPA (SIGReg)**, and **LeWorldModel**.

## Architecture

- **`core/xeno_jepa.h`**: Header-only C99/AVX2 engine implementing:
  - Bit-exact BF16 Top-15 exponent packing & register-level unpack (`memcmp == 0` roundtrip).
  - Zero-materialization fused 2-layer JEPA predictor GEMV (`D_in -> D_hid -> D_out`) with AVX2+FMA and exact scalar fallback.
  - Deterministic **SIGReg** (Sketched Isotropic Gaussian Regularization) covariance isotropy loss & gradient.
- **`xeno_jepa/__init__.py`**: Drop-in PyTorch `nn.Module` (`XenoJepaPredictor`) packing BF16 weights into XENO v7 / `.xnt` layout and dispatching to the C99/AVX2 shared library or exact Python fallback, plus `sigreg_loss`.
- **`tests/test_jepa_parity.c`**: C99 parity suite verifying BF16 `memcmp == 0`, predictor GEMV `max_abs_err < 1e-5` vs FP32 oracle, and SIGReg isotropy.

## Implementation status

- **Python predictor:** implemented in `xeno_jepa/__init__.py` and exercised by the Python CI job.
- **Native C predictor:** not yet implemented. `core/xeno_jepa.h` currently contains only a function declaration; it does not provide the BF16 pack/unpack, predictor forward, or SIGReg functions expected by the former `tests/test_jepa_parity.c`.
- **Native XPv4 world-memory engine:** implemented in `core/xeno_xpv4_world.h` and covered by the C99/AVX2 ASAN+UBSAN test.

The CI now tests the native XPv4 engine and Python JEPA predictor separately. No native JEPA C implementation or performance claim is implied.

## Contracts

1. **Bit-exact BF16 roundtrip**: Every packed weight tensor decodes bit-for-bit identically (`memcmp == 0`) to the original `uint16_t` BF16 buffer.
2. **Predictor parity**: Register-level fused GEMV matches the FP32 reference oracle within `max_abs_err < 1e-5`.
3. **SIGReg isotropy**: Centered unit-covariance embeddings yield loss `~0`, while collapsed/rank-deficient embeddings yield strictly positive loss and non-zero gradients.

## Quick Integration (CleanJepa / `eb_jepa`)

```python
import torch
from xeno_jepa import XenoJepaPredictor, sigreg_loss

pred = XenoJepaPredictor(d_in=384, d_hid=192, d_out=384)
z_ctx = torch.randn(8, 384)
z_tgt = pred(z_ctx)
loss = sigreg_loss(z_tgt)
```

## Build & Test

```bash
cc -O2 -Wall -Wextra -mavx2 -mfma -fsanitize=address,undefined tests/test_jepa_parity.c -lm -o test_jepa_parity
./test_jepa_parity
```
