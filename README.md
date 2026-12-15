# xeno-jepa

Experimental XENO components for JEPA-style predictors and world-memory research. The Python predictor and native XPv4 world-memory engine have different implementation status; **a native C JEPA predictor is not currently implemented**.

## Architecture

- **`core/xeno_jepa.h`**: declaration-only placeholder for a future native predictor; it is not a header-only implementation.
- **`xeno_jepa/__init__.py`**: Drop-in PyTorch `nn.Module` (`XenoJepaPredictor`) packing BF16 weights into XENO v7 / `.xnt` layout and dispatching to the C99/AVX2 shared library or exact Python fallback, plus `sigreg_loss`.

## Implementation status

- **Python predictor:** implemented in `xeno_jepa/__init__.py` and exercised by the Python CI job.
- **Native C predictor:** not yet implemented. `core/xeno_jepa.h` currently contains only a function declaration; it does not provide the BF16 pack/unpack, predictor forward, or SIGReg functions expected by the former `tests/test_jepa_parity.c`.
- **Native XPv4 world-memory engine:** implemented in `core/xeno_xpv4_world.h` and covered by the C99/AVX2 ASAN+UBSAN test.

The CI now tests the native XPv4 engine and Python JEPA predictor separately. No native JEPA C implementation or performance claim is implied.

## Current contracts

1. **Python BF16 roundtrip**: `pack_bf16_xeno` and `unpack_bf16_xeno` are intended to preserve BF16 bit patterns; exercise them with the Python tests.
2. **Python predictor**: the implemented `nn.Module` uses PyTorch linear layers and an optional packed-weight inference path. It does not dispatch to native C today.
3. **Native XPv4 world memory**: tested separately by the C99/AVX2 world-engine suite.
4. **Native C JEPA parity and SIGReg**: not yet available; no native-C performance claim is made.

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

Run the repository CI locally with the same commands used by the GitHub Actions workflow. The former native JEPA parity test was removed because it exercised APIs that were never implemented. Do not compile `core/xeno_jepa.h` as if it were a working predictor.
