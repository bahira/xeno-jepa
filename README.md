<div align="center">

# `xeno-jepa`

**Bit-Exact `BF16` XENO Backend, Block-`SO(3)` Lie Transport (`S4`), Certified Rollouts (`S5`) & `XPv4` World Memory for JEPA**

[![CI](https://github.com/bahira/xeno-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-jepa/actions/workflows/ci.yml)
[![CUDA Compile](https://github.com/bahira/xeno-jepa/actions/workflows/cuda-compile.yml/badge.svg)](https://github.com/bahira/xeno-jepa/actions/workflows/cuda-compile.yml)
[![Procrustes Invariance](https://github.com/bahira/xeno-jepa/actions/workflows/procrustes_invariance_ci.yml/badge.svg)](https://github.com/bahira/xeno-jepa/actions/workflows/procrustes_invariance_ci.yml)
[![Shift-Left](https://github.com/bahira/xeno-jepa/actions/workflows/shift-left.yml/badge.svg)](https://github.com/bahira/xeno-jepa/actions/workflows/shift-left.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Observatory-22c55e?logo=github)](https://bahira.github.io/xeno-jepa/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Live Observatory (`bahira.github.io/xeno-jepa`)](https://bahira.github.io/xeno-jepa/)** · **[Architecture](#architecture)** · **[Verified Results](#s4-jepa-vaektor-lie--s5-jepa-omega-rollout-2026-12-21)** · **[Quickstart](#install--quickstart)** · **[Build & Test](#build--test)** · **[Honest Limits](#honest-limits)**

</div>

---

Experimental XENO components for JEPA-style predictors and world-memory research. The repository includes a Python two-layer predictor, a native C `BF16` two-layer JEPA forward path, block-`SO(3)` Rodrigues Lie transport (`S4`), certified early-pruned rollouts (`S5`), and a separate native `XPv4` world-memory engine.

## Architecture

```mermaid
flowchart LR
    PY["xeno_jepa/__init__.py<br/>XenoJepaPredictor · sigreg_loss"]
    NAT["xeno_jepa/_native.py<br/>content-hashed JIT build (.so/.dll)"]
    C["core/xeno_jepa.c<br/>BF16-in / FP32-weight AVX2 + scalar"]
    WLD["core/xeno_xpv4_world.h<br/>XPv4 D=128 world memory"]
    S4["xeno_jepa/lie_transport.py<br/>S4 block-SO(3) Rodrigues"]
    S5["xeno_jepa/certified_rollout.py<br/>S5 certified rollout pruning"]
    CU["cuda/jepa_mppi_cuda.cu<br/>100K × H50 MPPI (sm_80/sm_90)"]
    PY --> NAT --> C
    PY --> WLD
    PY --> S4 --> S5 --> CU
```

## Components & Implementation Status

- **`core/xeno_jepa.h` + `core/xeno_jepa.c`**: native BF16-input / FP32-weight linear projection and two-layer inference forward with bias and GELU, AVX2 and scalar fallback. Inference only: no training, gradients, or native SIGReg gradients.
- **`xeno_jepa/__init__.py`**: PyTorch `nn.Module` (`XenoJepaPredictor`) with a packed-BF16 inference path, differentiable `sigreg_loss`, and inference-only native `sigreg_loss_native`. Dispatches to the native C forward when a compiler is available, and falls back to pure torch otherwise.
- **`xeno_jepa/_native.py`**: shared on-demand build of native libraries (JEPA projection, XPv4 world engine), cached by content hash of sources, flags, and compiler. Works on Windows (MinGW gcc, `.dll`) and POSIX (`cc`, `.so`).
- **`core/xeno_xpv4_world.h`**: vendored native XPv4 world-memory engine covered by the native world-engine CI job and rebuilt whenever its content hash changes.

### Current Contracts

1. **Python BF16 roundtrip**: `pack_bf16_xeno` and `unpack_bf16_xeno` preserve BF16 bit patterns; the top-15 exponent LUT is sorted ascending, matching the canonical C codec.
2. **Python predictor**: uses PyTorch linear layers and a packed-weight inference path dispatching to the native C projection when available.
3. **Native XPv4 world memory**: tested separately by the C99/AVX2 world-engine suite; Python wrapper reuses the same native build when a compiler is present.
4. **Native C inference**: two-layer BF16-input / FP32-weight forward path with GELU and native SIGReg loss, oracle-tested against an independent scalar oracle in scalar, AVX2, and ASan/UBSan builds.

## S4 `JEPA-VAEKTOR-LIE` & S5 `JEPA-OMEGA-ROLLOUT` (`2026-12-21`)

| Synergy | Module | Measured Result (`tests/test_lie_and_rollout.py`) |
| :--- | :--- | :--- |
| **`S4` `JEPA-VAEKTOR-LIE`** | `xeno_jepa/lie_transport.py` | Block-`SO(3)` Rodrigues latent transport: **`f64_norm_drift=3.55e-15`**, **`dot_drift=1.14e-13`**, **`f32_drift=1.91e-06`** |
| **`S5` `JEPA-OMEGA-ROLLOUT`** | `xeno_jepa/certified_rollout.py` | Clustered (`128×16`, `k=3`): **`48/2 048` steps (`97.7%` saved)**, exact top-3; Flat `[0,1]`: `1 612/2 048` (`21.3%` saved), exact |
| **`XPv4 D=128` World Memory** | `core/xeno_xpv4_world.h` | Clustered & low-rank **`99.61%` pruned**, sparse `40.31%`, uniform/heavy-tail `0.00%` (32/32 exact across all 5 dists) |

## Install & Quickstart

```bash
pip install -e .            # from a checkout; needs numpy and torch
pip install -e .[test]      # plus pytest
```

```python
import torch
from xeno_jepa import XenoJepaPredictor, sigreg_loss

pred = XenoJepaPredictor(d_in=384, d_hid=192, d_out=384)
z_ctx = torch.randn(8, 384)
z_tgt = pred(z_ctx)
loss = sigreg_loss(z_tgt)
```

Open [`notebooks/xeno_jepa_t4.ipynb`](notebooks/xeno_jepa_t4.ipynb) in Google Colab (T4 GPU) for synthetic BF16 roundtrip, Python predictor smoke checks, SIGReg finiteness, and scalar/AVX2 native parity.

## Build & Test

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

### DGX Spark CUDA (`S4+S5` 100K-Trajectory Block-`SO(3)` MPPI on `GB10 sm_121`)

Zero-dependency CUDA C++17 Rodrigues Lie-transport rollout planner (`cuda/jepa_mppi_cuda.cu`, `100K × H50`, `16` blocks, `S5` certified early pruning, verifying exact optimum & `norm_drift < 1e-4`):

```bash
git pull && bash cuda/dgx_spark_bench.sh
```

CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

## Honest Limits

- No end-to-end trained-model JEPA performance claim or CUDA-native JEPA predictor training kernel is made here.
- Native C forward and native SIGReg are inference-only; training keeps differentiable PyTorch `sigreg_loss` (no Python-to-C gradients).
- On uniform or heavy-tailed vectors, `XPv4 D=128` world memory honestly prunes `0.00%` (while staying 32/32 exact).
- `core/xeno_xpv4_world.h` is vendored in this repo because no exact upstream copy existed in sibling `xpv4-*` repos.
- `cuda-compile.yml` verifies compilation across `sm_80`/`sm_90`/`compute_90`; `sm_121` runtime benchmarks remain outside CPU CI.

## XENO 20-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v1.6.0` (`@packed`, `@warp_reduce`, `@kulisch`, `--cuda-graph`, `wasm32`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`AGPL-3.0-only`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`AGPL-3.0-only`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`AGPL-3.0-only`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
