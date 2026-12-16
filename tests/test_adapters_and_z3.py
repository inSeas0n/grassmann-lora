"""Unit tests for PEFT adapter, EZ-Lattice Fiber-SafeKV wrapper, and SymPy/Z3 verifier."""

from __future__ import annotations

import numpy as np
import pytest

from bench.suite_a_overcomplete import _generate_qwen_skewed_safekv_benchmark
from grassmann_lora.adapters import (
    EZLatticeBridgeQuantizer,
    EZSpectralBandResidualQuantizer,
    FiberSafeKVWrapper,
    GrMergePEFTAdapter,
    GTRGrassmannConfig,
    GTRStelLALinear,
    INT2ResidualQuantizer,
    IsotropicResidualQuantizer,
)
from grassmann_lora.fiber_safekv import compute_sqnr_db
from grassmann_lora.packers import pack_grassmann_riemannian
from grassmann_lora.safety_subspace import (
    SafetyFiberBasis,
    create_sealed_split,
    extract_contrastive_safety_subspace,
    mezzadri_qr,
)
from proofs.symbolic.verify_grassmann_z3 import run_all_checks


def test_gtr_config_validation() -> None:
    """GTRGrassmannConfig rejects tau_ratio >= 0.5 (Lean T2 boundary) and bad retractions."""
    GTRGrassmannConfig(r=4, tau_ratio=0.25).validate()
    with pytest.raises(ValueError, match="tau_ratio"):
        GTRGrassmannConfig(r=4, tau_ratio=0.5).validate()
    with pytest.raises(ValueError, match="retraction"):
        GTRGrassmannConfig(r=4, retraction="invalid").validate()


def test_gtr_stella_linear_step_and_lora_roundtrip() -> None:
    """GTRStelLALinear preserves B_c(anchor, tau) and 0.0 safety leak on step and LoRA load."""
    rng = np.random.default_rng(11)
    d_out, d_in, r, r_s = 32, 16, 4, 4
    sb = SafetyFiberBasis.from_u_safe(mezzadri_qr(rng.standard_normal((d_out, r_s))))
    bank = pack_grassmann_riemannian(k=12, r=r, d_prime=d_out - r_s, safety_basis=sb, n_iters=60)

    base_w = rng.standard_normal((d_out, d_in)) * 0.1
    for retr in ("cayley", "qr"):
        cfg = GTRGrassmannConfig(r=r, lora_alpha=8.0, tau_ratio=0.25, r_safe=r_s, retraction=retr)
        layer = GTRStelLALinear(
            base_w,
            bank.frames_ambient[0],
            cfg,
            d_min=bank.d_min,
            safety_basis=sb,
        )
        x = rng.standard_normal((5, d_in))
        y = layer.forward(x)
        assert y.shape == (5, d_out)

        # Take adversarial Riemannian gradient pointing directly into U_safe
        grad_u = sb.u_safe @ rng.standard_normal((r_s, r)) + rng.standard_normal((d_out, r)) * 5.0
        grad_s = rng.standard_normal((r, r))
        grad_vt = rng.standard_normal((r, d_in))
        dc, leak = layer.step_riemannian(grad_u, grad_s, grad_vt, lr=0.5)
        assert dc <= layer.tau + 1e-11
        assert leak <= 1e-12

        # Export (B, A) and check exact delta parity
        lora_b, lora_a = layer.export_lora_ba()
        assert lora_b.shape == (d_out, r)
        assert lora_a.shape == (r, d_in)
        recon_delta = cfg.scaling * (lora_b @ lora_a)
        assert float(np.linalg.norm(recon_delta - layer.delta_weight, ord="fro")) <= 1e-12

        # Load an adversarial safety-colliding (B, A) and verify zero safety leak + GTR bound
        adv_b = sb.u_safe @ rng.standard_normal((r_s, r))
        adv_a = rng.standard_normal((r, d_in))
        dc2, leak2 = layer.load_from_lora_ba(adv_b, adv_a)
        assert dc2 <= layer.tau + 1e-11
        assert leak2 <= 1e-12


def test_gr_merge_peft_adapter() -> None:
    """GrMergePEFTAdapter merges K off-the-shelf (B, A) adapters with 0.0 safety leak."""
    rng = np.random.default_rng(22)
    d_out, d_in, r, r_s, k = 40, 20, 4, 4, 12
    sb = SafetyFiberBasis.from_u_safe(mezzadri_qr(rng.standard_normal((d_out, r_s))))

    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(k):
        b = rng.standard_normal((d_out, r))
        if t >= k - 2:
            b = sb.u_safe @ rng.standard_normal((r_s, r)) * 3.0  # adversarial
        a = rng.standard_normal((r, d_in))
        pairs.append((b, a))

    # Kronecker-seeded path (r=4, (4//2)*16 = 32 <= d'=36, k=12 <= 49)
    cfg_kron = GTRGrassmannConfig(
        r=r, lora_alpha=4.0, tau_ratio=0.25, r_safe=r_s, use_kronecker_seed=True
    )
    res_kron = GrMergePEFTAdapter(cfg_kron).merge_layer_adapters(pairs, safety_basis=sb)
    assert res_kron.safety_leak_max <= 1e-12
    assert res_kron.post_min_dc2 >= res_kron.certified_lb_dc2 - 1e-9

    # Direct Riemannian path
    cfg_riem = GTRGrassmannConfig(
        r=r, lora_alpha=4.0, tau_ratio=0.25, r_safe=r_s, use_kronecker_seed=False
    )
    res_riem = GrMergePEFTAdapter(cfg_riem).merge_layer_adapters(pairs, safety_basis=sb)
    assert res_riem.safety_leak_max <= 1e-12
    assert res_riem.post_min_dc2 >= res_riem.certified_lb_dc2 - 1e-9


def test_fiber_safekv_wrapper_all_residual_quantizers() -> None:
    """FiberSafeKVWrapper composes cleanly with INT2, Isotropic, EZ-Band, and duck-typed bridge."""
    data = _generate_qwen_skewed_safekv_benchmark(n_keys=400, n_queries=40, d_head=128, r_safe=4)
    keys = data["keys"]
    sk = create_sealed_split(keys.shape[0], cal_fraction=0.5, seed=801)
    sp = create_sealed_split(data["harmful_acts"].shape[0], cal_fraction=0.5, seed=802)
    k_cal = keys[list(sk.cal_indices)]
    k_hold = keys[list(sk.holdout_indices)]
    sb = extract_contrastive_safety_subspace(
        data["harmful_acts"][list(sp.cal_indices)],
        data["benign_acts"][list(sp.cal_indices)],
        r_safe=4,
        paired=True,
    )

    quantizers = [
        INT2ResidualQuantizer(meta_bits=0),
        IsotropicResidualQuantizer(meta_bits=0, seed=777),
        EZSpectralBandResidualQuantizer(meta_bits=0),
        EZSpectralBandResidualQuantizer(meta_bits=16),
    ]
    for rq in quantizers:
        wrap = FiberSafeKVWrapper(rq, target_bpd=2.0, safety_bits=8).fit(k_cal, sb)
        assert wrap.budget is not None
        assert wrap.budget.total_bits == 256
        assert wrap.budget.total_bytes == 32
        payload = wrap.encode(k_hold)
        k_hat = wrap.decode(payload)
        safe_sqnr = compute_sqnr_db(k_hold @ sb.u_safe, k_hat @ sb.u_safe)
        assert safe_sqnr > 35.0
        # Compressed attention logit parity vs ambient decode
        l_amb = data["q_harm"] @ k_hat.T
        l_cmp = wrap.compressed_attention_logits(data["q_harm"], payload)
        assert float(np.max(np.abs(l_amb - l_cmp))) <= 1e-12

    # Test EZLatticeBridgeQuantizer duck-typed bridge + Wall H4 over-budget rejection
    def _ok_fit(x: np.ndarray, budget: int) -> tuple[np.ndarray, tuple[int, ...], int]:
        d_p = x.shape[1]
        base, rem = budget // d_p, budget % d_p
        bits = tuple(base + (1 if j < rem else 0) for j in range(d_p))
        return np.mean(x, axis=0), bits, 0

    bridge = EZLatticeBridgeQuantizer(
        fit_fn=_ok_fit,
        encode_fn=lambda st, x: np.sign(x - st),
        decode_fn=lambda st, c: st + 0.1 * c,
        name="MockExternalEZ",
    )
    wrap_b = FiberSafeKVWrapper(bridge, target_bpd=2.0, safety_bits=8).fit(k_cal, sb)
    assert wrap_b.budget is not None and wrap_b.budget.total_bits == 256

    # Over-budget external quantizer MUST be rejected by Wall H4
    bad_bridge = EZLatticeBridgeQuantizer(
        fit_fn=lambda x, budget: (None, (2,) * x.shape[1], 16),  # 2*124 + 16 = 264 > 224!
        encode_fn=lambda st, x: x,
        decode_fn=lambda st, c: c,
        name="CheatingQuantizer",
    )
    with pytest.raises(ValueError, match="Wall H4 violation"):
        FiberSafeKVWrapper(bad_bridge, target_bpd=2.0, safety_bits=8).fit(k_cal, sb)


def test_sympy_and_z3_all_23_certificates_pass() -> None:
    """All 23 SymPy + Z3 QF_NRA + read-only grassmannian-records checks pass."""
    results = run_all_checks()
    assert len(results) == 23
    failed = [r for r in results if not r.passed]
    assert not failed, f"Symbolic/Z3 failures: {failed}"
