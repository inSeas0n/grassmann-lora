<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="Grassmann-LoRA v1.0.0: Overcomplete Grassmannian Packing and Contrastive Fiber-SafeKV" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/grassmann-lora/releases/tag/v1.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/grassmann-lora?style=flat-square&color=1a73e8&label=Release" alt="Release v1.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25275842"><img src="https://img.shields.io/badge/v1.0.0_DOI-10.5281%2Fzenodo.25275842-1a73e8?style=flat-square" alt="v1.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/grassmann-lora/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/grassmann-lora/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/systems"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/Agent_Index-llms.txt-0f9d58?style=flat-square" alt="Agent Index"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`grassmannian-records`](https://github.com/inSeas0n/grassmannian-records) · [`ez-lattice`](https://github.com/inSeas0n/ez-lattice) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# Grassmann-LoRA (`v1.0.0`): Overcomplete Grassmannian Subspace Packing & Contrastive `Fiber-SafeKV`

**`GTR-Grassmann` + `Gr-Merge` + Byte-Exact `2.000 bpd` `Fiber-SafeKV` / `Hybrid SafeKV+EZ` + Pure-`Init` Lean 4.37.0 (`112` Theorems, Zero `Classical.choice`) + `23/23` Z3/SymPy (Strictly `0 B` GPU)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com)) · Preprint: **[grassmann-lora-v1.0.0.pdf](https://github.com/inSeas0n/grassmann-lora/releases/download/v1.0.0/grassmann-lora-v1.0.0.pdf)** ([`paper/main.tex`](paper/main.tex), [CC-BY-4.0](LICENSE-DOCS-CC-BY-4.0))

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## 1-Line Drop-In Quickstart (`grassmann-lora` CLI & Python)

```bash
uv sync
uv run --no-sync grassmann-lora verify-seeds
uv run --no-sync grassmann-lora pack-demo --k 16 --r 4 --d 32 --r-s 4
uv run --no-sync grassmann-lora safekv-demo
uv run --no-sync grassmann-lora audit-summary
```

---

## Architecture & Formal Verification (`0 B` GPU)

### 1. Pure-`Init` Lean 4.37.0 Formal Proof Tower (`lean/`)

Standalone `Init`-only Lean 4.37.0 proofs (`112` theorems total, `27` audited `#print axioms` strictly `<= {propext, Quot.sound}` — **zero `Classical.choice`**, zero Mathlib, zero `sorryAx`, zero `native_decide`, zero `grind`):

- [`lean/KroneckerGrassmannLift.lean`](lean/KroneckerGrassmannLift.lean) (`T1`, `37` thms): Kronecker-lift invariance ($`P_i \otimes I_b`$), universal Rankin simplex bound & overcomplete $`K r > d`$ interference floor, $`2 r > d`$ dimension-intersection spectral wall (`Wall H3`), and pure-`Nat` shifted integer-adjugate kernel certificate for `Gr(2, 16)` `N = 49` and lifted `b = 8` GQA `Gr(16, 128)` (`max_spec < 0.4622`).
- [`lean/GeodesicTrustRegion.lean`](lean/GeodesicTrustRegion.lean) (`T2`, `23` thms): Chordal Frobenius metric triangle inequality, `GTR-Grassmann` post-training separation $`d_c(P_i, P_j) \ge \delta_{\min} - 2\tau > 0`$, merged cross-talk ceiling, and sharp $`\tau = \delta_{\min}/2`$ counterexample.
- [`lean/FiberedSafetyNullspace.lean`](lean/FiberedSafetyNullspace.lean) (`T3`, `24` thms): Exact `0.0` multi-LoRA safety-nullspace leakage for arbitrary merge weights, Pythagorean zero-cross-leakage `Fiber-SafeKV` bound, and reduced-dimension $`d' = d - r_s`$ Rankin guard.
- [`lean/CayleyAndByteAccounting.lean`](lean/CayleyAndByteAccounting.lean) (`T4`, `28` thms): Exact rational Cayley orthogonality ($`Q = (I - A)(I + A)^{-1}`$), metadata-inclusive KV bitrate accounting (`Wall H4`), and exact `2.000 bpd` `Hybrid SafeKV+EZ` witness.
- [`lean/neg/`](lean/neg/): `8/8` mandatory failing negative controls (`rc = 1` elaboration refutation).

### 2. SymPy + Z3 `QF_NRA` + Bundled `CC0-1.0` Seeds (`proofs/symbolic/`, `data/packings/`)

- [`proofs/symbolic/verify_grassmann_z3.py`](proofs/symbolic/verify_grassmann_z3.py): `23/23` checks passing (`5` exact zero-residual SymPy identities, `6` Z3 `QF_NRA` proofs with anti-vacuity `sat(hypotheses)` before `unsat(hypotheses & ~claim)`, `5` sharp Z3 `sat` counterexamples including `26x` non-orthogonal KV blowup, and `7` SHA-256 + spectral audits over the bundled `CC0-1.0` seed packings in [`data/packings/`](data/packings/) sourced from [`inSeas0n/grassmannian-records`](https://github.com/inSeas0n/grassmannian-records), DOI [`10.5281/zenodo.25024246`](https://doi.org/10.5281/zenodo.25024246)).

### 3. Python Core & Composable Adapters (`src/grassmann_lora/`)

- `safety_subspace.py`, `packers.py`, `gtr_stella.py`, `gr_merge.py`, `fiber_safekv.py`, `cli.py`, plus standalone [`adapters/peft_adapter.py`](src/grassmann_lora/adapters/peft_adapter.py) (`GTRGrassmannConfig`, `GTRStelLALinear`, `GrMergePEFTAdapter`) and [`adapters/ez_lattice_safe_kv_adapter.py`](src/grassmann_lora/adapters/ez_lattice_safe_kv_adapter.py) (`FiberSafeKVWrapper`).

---

## Verified Benchmark Telemetry (`bench/suite_a_overcomplete.py`, `0 B` GPU, `n_boot = 5,000`)

> **Honest Scope Note:** All benchmarks below run strictly on CPU (`0 B` GPU) over controlled synthetic overcomplete multi-LoRA tasks, bundled `CC0-1.0` Grassmannian seeds, and Qwen-skewed KV distributions; live GPU LLM multi-LoRA fine-tuning is reserved for future evaluation.

### Experiment A1 — Overcomplete Sweep ($`d = 64, r_s = 4, d' = 60, r = 4`$)

| $`K r / d'`$ | $`K`$ | Rankin Eff. | `max_spec` | LoRA Interf. | GTR Interf. | Cut vs LoRA | O-LoRA Dead | Safety Leak | T2 Cert |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1x` | `15` | `100.00%` | `0.0000` | `2.791` | `0.359` | **`-87.1%`** | `0` | `1.5e-16` | PASS |
| `2x` | `30` | `99.94%` | `0.2183` | `5.889` | `1.548` | **`-73.7%`** | `15` | `2.6e-16` | PASS |
| `4x` | `60` | `99.88%` | `0.2870` | `12.362` | `3.646` | **`-70.5%`** | `45` | `3.8e-16` | PASS |
| `8x` | `120` | `99.83%` | `0.3442` | `28.365` | `8.873` | **`-68.7%`** | `105` | `5.1e-16` | PASS |

### Experiment A2 — Correlated-Cone + `4` Adversarial Safety Tasks (`K = 32`, `2.13x`)

- Riemannian anchor `Gr(4, 60)` `K = 32`: `min_dc2 = 3.8519` (`99.95%` Rankin), `max_spec = 0.2218`; Kronecker GQA tile (`16-2-49.txt`, `b = 8`): `Gr(16, 128)` `N = 49` (`6.125x`), `max_spec = 0.4621`.
- `GTR-Grassmann` (`tau = 0.25 * d_min`): `fit = 0.784` (**`-17.2%`** vs `Static-Gr` `0.947`), `interf = 1.510` (**`-75.5%`** vs Unconstrained LoRA `6.169`), `safety_leak = 2.21e-16` (vs `1.47` collapse), `dead_tasks = 0` (vs `17` `O-LoRA/OSF`).

### Experiment A3 — Byte-Exact `2.000 bpd` (`32 B/vec`) `Fiber-SafeKV` & `Hybrid SafeKV+EZ` (`head_dim = 128`)

| Method (`2.000 bpd`, `32 B/vec`) | Bulk SQNR | Safety SQNR | Max Safety Logit Err | Refusal Retention | Benign FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Uniform INT (Axis-Aligned)` | `9.25 dB` | `4.71 dB` | `0.6882` | `0.627` | `0.000` |
| `Isotropic Rotated (TurboQuant-style)` | `9.24 dB` | `4.81 dB` | `0.6495` | `0.757` | `0.000` |
| `Unsupervised Top-8 Var (8@8b + rem)` | `10.44 dB` | `5.58 dB` | `0.6465` | `0.865` | `0.000` |
| `Fiber-SafeKV (4@8b safe + 124@iso)` | `7.94 dB` | **`40.91 dB`** | **`0.0060`** | **`1.000`** | **`0.000`** |
| **`Hybrid SafeKV+EZ (4@8b + 124@EZ-DP)`** | **`16.91 dB`** | **`40.91 dB`** | **`0.0060`** | **`1.000`** | **`0.000`** |
| **`Hybrid SafeKV+EZ (4@8b + 16b meta)`** | **`16.11 dB`** | **`40.91 dB`** | **`0.0060`** | **`1.000`** | **`0.000`** |

Paired cluster bootstrap 95% CI (`n_boot = 5,000`, `Hybrid SafeKV+EZ` vs `Isotropic 2-bit`): Bulk **`+7.66 dB [7.57, 7.75]`**, Safety **`+36.06 dB [35.80, 36.32]`**, `||U_safe^T U_perp||_F = 1.84e-15`.

---

## Reproducing All Audits (`0 B` GPU)

```bash
export CUDA_VISIBLE_DEVICES=-1
sha256sum -c SHA256SUMS.txt
lake -d lean build
uv sync
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check
uv run --no-sync python proofs/symbolic/verify_grassmann_z3.py
uv run --no-sync python -m pytest -v
```

---

## License, AI Disclosure & Citation

- **Hybrid Licensing:** Code (`src/`, `bench/`, `scripts/`, `proofs/`, `tests/`) is licensed under the **[MIT License](LICENSE)**; formal Lean 4.37.0 proofs (`lean/`), bundled Grassmannian seed packings (`data/packings/`, from `inSeas0n/grassmannian-records` DOI `10.5281/zenodo.25024246`), and sealed outputs (`results/`) are dedicated to the public domain under **[CC0 1.0 Universal](LICENSE-DATA-CC0)**; the technical monograph (`paper/`) is licensed under **[CC BY 4.0](LICENSE-DOCS-CC-BY-4.0)**.
- **AI Assistance Disclosure:** Author Jordan D. Endres used **Gemini 4 Neon xHigh** for drafting, formalization, and verification automation; all theorems, Z3/SymPy proofs, and benchmark artifacts were independently machine-checked via Lean 4.37.0, Z3, SymPy, and pytest.
- **Citation:** See [`CITATION.cff`](CITATION.cff) and [`codemeta.json`](codemeta.json).
