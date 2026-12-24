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

## S4 `JEPA-VAEKTOR-LIE` & S5 `JEPA-OMEGA-ROLLOUT` (`2026-12-21`)

Live Observatory Page: **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)**

| Synergy | Module | Measured Result (`tests/test_lie_and_rollout.py`) |
| :--- | :--- | :--- |
| **`S4` `JEPA-VAEKTOR-LIE`** | `xeno_jepa/lie_transport.py` | Block-$SO(3)$ Rodrigues latent transport: **`f64_norm_drift=3.55e-15`**, **`dot_drift=1.14e-13`**, **`f32_drift=1.91e-06`** |
| **`S5` `JEPA-OMEGA-ROLLOUT`** | `xeno_jepa/certified_rollout.py` | Clustered (`128×16`, `k=3`): **`48/2 048` steps (`97.7%` saved)**, exact top-3; Flat `[0,1]`: `1 612/2 048` (`21.3%` saved), exact |
| **`XPv4 D=128` World Memory** | `core/xeno_xpv4_world.h` | Clustered & low-rank **`99.61%` pruned**, sparse `40.31%`, uniform/heavy-tail `0.00%` (32/32 exact across all 5 dists) |

## XENO 13-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Hub (`M1`–`M10` & `S1`–`S10` + Fanfare) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `XENO-PTE`, `XENO-LAZARUS`, `XPv4-ADAPTIVE`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v1.6.0 compiler (C99 / AVX-512 `vpternlogd` / CUDA `lop3` / WGSL) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT) & `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT (`299.38 GG/s`), `SPUR-KAN` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1 VAEKTOR-CERTIFIED` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF CI boot) + `XENO-BARE-BRAIN` (`B11`+`B12`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (JS/C99/WASM) + `S2` branch-and-bound | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certificates + `S3` super-page router | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) Lie transport + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | Lossless screen-capture codec + `S6` CRC32C GF(2) tile self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Compressed columnar OLAP + `S7` certified exact `TOP-K` + `S8 PLATO-DB` + CRC32C | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |

## DGX Spark CUDA (`S4+S5` 100K-Trajectory Block-`SO(3)` MPPI on `GB10 sm_121`)

Zero-dependency CUDA C++17 Rodrigues Lie-transport rollout planner (`cuda/jepa_mppi_cuda.cu`, `100K × H50`, `16` blocks, `S5` certified early pruning, verifying exact optimum & `norm_drift < 1e-4`):

```bash
git pull && bash cuda/dgx_spark_bench.sh
```

CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).
