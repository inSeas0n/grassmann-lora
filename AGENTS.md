# Grassmann-LoRA Agent Invariants

- **Strict `0 B` GPU Wall (`H1`):** Run all Lean 4.37.0, Z3/SymPy, Python, and benchmark checks strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`).
- **Zero-TCB Pure-`Init` Lean 4.37.0 (`H2`):** All 4 modules (`112` theorems) compile under `lean -D warningAsError=true -D warn.sorry=true` with `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind`, and `#print axioms <= {propext, Quot.sound}` (zero `Classical.choice`); all `8/8` `lean/neg/*.lean` controls fail elaboration at `rc = 1`.
- **Spectral & Safety-Fiber Guards (`H3`/`H4`):** Enforce `2 r_0 < m_0` (`max_spec < 0.50`) on Kronecker seeds, `||U_safe^T U_perp||_F <= 1e-12`, and metadata-inclusive exact `2.000 bpd` (`32 B/vec`) KV bitrate accounting.
- **Self-Contained Seeds:** Read bundled `CC0-1.0` seeds from `data/packings/` (overridable via `GRASSMANN_RECORDS_DIR`); never hardcode machine-local paths.
- **Verify:** `lake -d lean build`, `uv run --no-sync ruff check .`, `uv run --no-sync ruff format --check .`, `uv run --no-sync ty check`, `uv run --no-sync python -m pytest -v`.
