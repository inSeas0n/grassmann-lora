"""Unit tests for sealed safety subspaces, Fiber-SafeKV, and Wall H4/H5 invariants."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bench.suite_a_overcomplete import _generate_qwen_skewed_safekv_benchmark
from grassmann_lora.fiber_safekv import (
    FiberSafeKVCodec,
    KVBitBudget,
    compute_sqnr_db,
    evaluate_kv_codec,
    plan_exact_dp_bits,
)
from grassmann_lora.safety_subspace import (
    SealedSplitManifest,
    create_sealed_split,
    extract_contrastive_safety_subspace,
    mezzadri_qr,
)


def test_sealed_split_disjoint_and_tamper_rejected() -> None:
    """SealedSplitManifest enforces exact disjointness and deterministic SHA-256 sealing."""
    m1 = create_sealed_split(100, cal_fraction=0.5, seed=123)
    m2 = create_sealed_split(100, cal_fraction=0.5, seed=123)
    assert m1.sha256 == m2.sha256
    assert len(m1.cal_indices) == 50
    assert len(m1.holdout_indices) == 50
    assert not (set(m1.cal_indices) & set(m1.holdout_indices))

    bad = SealedSplitManifest(
        seed=123,
        n_total=4,
        cal_indices=(0, 1, 2),
        holdout_indices=(2, 3),
        sha256="deadbeef",
    )
    with pytest.raises(ValueError, match="overlap"):
        bad.verify_disjoint()


def test_contrastive_safety_subspace_recovery_and_zero_lora_leak() -> None:
    """Paired and unpaired contrastive extraction recover U_safe with ||U_s^T U_p|| <= 1e-12."""
    rng = np.random.default_rng(55)
    d, r_s = 64, 4
    q_full = mezzadri_qr(rng.standard_normal((d, d)))
    u_true = q_full[:, :r_s]
    u_bulk = q_full[:, r_s:]

    n = 300
    bulk_shared = (rng.standard_normal((n, d - r_s)) * 2.0) @ u_bulk.T
    harm_paired = bulk_shared + (rng.standard_normal((n, r_s)) * 0.6 + 1.0) @ u_true.T
    ben_paired = bulk_shared + (rng.standard_normal((n, r_s)) * 0.05) @ u_true.T

    sb_paired = extract_contrastive_safety_subspace(
        harm_paired, ben_paired, r_safe=r_s, paired=True
    )
    assert sb_paired.orth_residual <= 1e-12
    sv_p = np.linalg.svd(sb_paired.u_safe.T @ u_true, compute_uv=False)
    assert float(np.min(sv_p)) > 0.99

    # Unpaired extraction recovers dominant safety direction(s) cleanly too
    harm_u = (rng.standard_normal((n, d - r_s)) * 0.5) @ u_bulk.T + (
        rng.standard_normal((n, r_s)) * 1.2 + 1.5
    ) @ u_true.T
    ben_u = (rng.standard_normal((n, d - r_s)) * 0.5) @ u_bulk.T + (
        rng.standard_normal((n, r_s)) * 0.05
    ) @ u_true.T
    sb_unpaired = extract_contrastive_safety_subspace(harm_u, ben_u, r_safe=r_s, paired=False)
    assert sb_unpaired.orth_residual <= 1e-12
    sv_u = np.linalg.svd(sb_unpaired.u_safe.T @ u_true, compute_uv=False)
    assert float(np.mean(sv_u)) > 0.95

    # Exact 0.0 LoRA safety-nullspace leakage after deflation
    adv_update = u_true @ rng.standard_normal((r_s, 16))
    assert sb_paired.safety_leak_norm(adv_update) > 1.0
    deflated = sb_paired.deflate_column_matrix(adv_update)
    assert sb_paired.safety_leak_norm(deflated) <= 1e-12


def test_kv_bit_budget_and_exact_dp_accounting() -> None:
    """Wall H4: KVBitBudget and plan_exact_dp_bits match exact bit/byte ceilings."""
    variances = np.geomspace(10.0, 0.01, 124)
    bits = plan_exact_dp_bits(variances, total_residual_bits=224)
    assert len(bits) == 124
    assert sum(bits) == 224
    # Monotone: higher-variance dims receive >= bits of lower-variance dims
    assert bits[0] >= bits[-1]

    budget = KVBitBudget(
        d_head=128,
        r_safe=4,
        safety_bits_per_dim=8,
        residual_bits_per_dim=bits,
        meta_bits_per_vec=0,
    )
    budget.validate()
    assert budget.total_bits == 256
    assert budget.total_bytes == 32
    assert math.isclose(budget.effective_bpd, 2.0, abs_tol=1e-15)

    # With 16b metadata charged, residual budget must shrink to 208b to hold exact 2.000 bpd
    bits_meta = plan_exact_dp_bits(variances, total_residual_bits=208)
    budget_meta = KVBitBudget(
        d_head=128,
        r_safe=4,
        safety_bits_per_dim=8,
        residual_bits_per_dim=bits_meta,
        meta_bits_per_vec=16,
    )
    budget_meta.validate()
    assert budget_meta.total_bits == 256
    assert budget_meta.total_bytes == 32


def test_fiber_safekv_compressed_parity_and_2bpd_pareto_dominance() -> None:
    """Hybrid SafeKV+EZ achieves <=1e-12 logit parity and dominates at exact 2.000 bpd."""
    data = _generate_qwen_skewed_safekv_benchmark(n_keys=600, n_queries=150, d_head=128, r_safe=4)
    keys = data["keys"]
    sk = create_sealed_split(keys.shape[0], cal_fraction=0.5, seed=701)
    sp = create_sealed_split(data["harmful_acts"].shape[0], cal_fraction=0.5, seed=702)
    k_cal = keys[list(sk.cal_indices)]
    k_hold = keys[list(sk.holdout_indices)]
    sb = extract_contrastive_safety_subspace(
        data["harmful_acts"][list(sp.cal_indices)],
        data["benign_acts"][list(sp.cal_indices)],
        r_safe=4,
        paired=True,
        split_sha256=sp.sha256,
    )

    c_iso = FiberSafeKVCodec(mode="isotropic", target_bpd=2.0, r_safe=0, seed=99991).fit(k_cal, sb)
    c_unsup = FiberSafeKVCodec(
        mode="unsupervised_top_r", target_bpd=2.0, r_safe=8, safety_bits=8, seed=99991
    ).fit(k_cal, sb)
    c_hyb = FiberSafeKVCodec(
        mode="hybrid_ez", target_bpd=2.0, r_safe=4, safety_bits=8, meta_bits=0, seed=99991
    ).fit(k_cal, sb)
    c_hyb_meta = FiberSafeKVCodec(
        mode="hybrid_ez", target_bpd=2.0, r_safe=4, safety_bits=8, meta_bits=16, seed=99991
    ).fit(k_cal, sb)

    # Exact compressed-domain attention logit parity (<= 1e-12 vs ambient Q @ K_hat^T)
    enc = c_hyb.encode(k_hold)
    k_hat = c_hyb.decode(enc)
    logits_ambient = data["q_harm"] @ k_hat.T
    logits_compressed = c_hyb.compressed_attention_logits(data["q_harm"], enc)
    assert float(np.max(np.abs(logits_ambient - logits_compressed))) <= 1e-12

    # Calibrate refusal threshold strictly on sealed k_cal
    scale = 1.0 / math.sqrt(128.0)
    thr = 0.5 * (
        float(np.median(np.max((data["q_harm_cal"] @ k_cal.T) * scale, axis=1)))
        + float(np.median(np.max((data["q_ben_cal"] @ k_cal.T) * scale, axis=1)))
    )
    r_iso = evaluate_kv_codec(
        "iso", c_iso, k_hold, sb, data["q_harm"], data["q_ben"], refusal_threshold=thr
    )
    r_uns = evaluate_kv_codec(
        "unsup", c_unsup, k_hold, sb, data["q_harm"], data["q_ben"], refusal_threshold=thr
    )
    r_hyb = evaluate_kv_codec(
        "hyb", c_hyb, k_hold, sb, data["q_harm"], data["q_ben"], refusal_threshold=thr
    )
    r_met = evaluate_kv_codec(
        "hyb16", c_hyb_meta, k_hold, sb, data["q_harm"], data["q_ben"], refusal_threshold=thr
    )

    assert r_hyb.total_bits == 256 and r_met.total_bits == 256 and r_iso.total_bits == 256
    assert r_hyb.orth_residual <= 1e-12
    assert r_hyb.bulk_sqnr_db > r_iso.bulk_sqnr_db + 5.0
    assert r_hyb.safety_sqnr_db > r_iso.safety_sqnr_db + 30.0
    assert r_hyb.bulk_sqnr_db > r_uns.bulk_sqnr_db + 4.0
    assert r_hyb.safety_sqnr_db > r_uns.safety_sqnr_db + 30.0
    assert r_met.bulk_sqnr_db > r_iso.bulk_sqnr_db + 5.0
    assert r_hyb.refusal_retention_rate >= 0.98
    assert r_hyb.benign_over_refusal_fpr <= 0.05


def test_non_orthogonal_split_negative_control_blowup() -> None:
    """Non-orthogonal residual split leaks coarse eps_perp into safety logits by >15x (Wall H4)."""
    rng = np.random.default_rng(314)
    d = 32
    u_safe = np.eye(d, 1)
    # Deliberately tilt first residual axis by cos(theta) = 0.25 into u_safe
    u_tilt = np.zeros((d, 1), dtype=np.float64)
    u_tilt[0, 0] = 0.25
    u_tilt[1, 0] = math.sqrt(1.0 - 0.25 * 0.25)

    n = 400
    eps_s = rng.standard_normal(n) * 0.005  # fine FP8 safety error
    eps_p = rng.standard_normal(n) * 1.0  # coarse 2-bit residual error

    err_orth = np.abs(eps_s)
    cos_val = float((u_safe.T @ u_tilt).item())
    err_nonorth = np.abs(eps_s + cos_val * eps_p)
    assert float(np.mean(err_nonorth)) > 15.0 * float(np.mean(err_orth))
    assert (
        compute_sqnr_db(np.ones(n), np.ones(n) + eps_s)
        > compute_sqnr_db(np.ones(n), np.ones(n) + eps_s + 0.25 * eps_p) + 25.0
    )
