"""Unit tests for Grassmannian packers, Wall H3 spectral guards, GTR-StelLA, and Gr-Merge."""

from __future__ import annotations

import math

import numpy as np
import pytest

from grassmann_lora.gr_merge import (
    gr_merge_adapters,
    merge_dare,
    merge_olora_osf,
    merge_task_arithmetic,
    merge_ties,
)
from grassmann_lora.gtr_stella import (
    assign_tasks_to_slots,
    cayley_orthogonal_matrix,
    cayley_retract,
    chordal_distance,
    chordal_distance_sq,
    fit_gtr_stella_adapter,
    procrustes_align,
    project_to_gtr_ball,
    qr_retract,
)
from grassmann_lora.packers import (
    DEFAULT_RECORDS_DIR,
    build_kronecker_lifted_bank,
    kronecker_lift_frames,
    load_grassmannian_record,
    measure_packing,
    overcomplete_overlap_floor,
    pack_grassmann_riemannian,
    rankin_simplex_ceiling,
)
from grassmann_lora.safety_subspace import SafetyFiberBasis, mezzadri_qr


def test_rankin_and_overcomplete_floor_identities() -> None:
    """Rankin ceiling + overcomplete floor satisfy exact algebraic identities."""
    # Gr(2, 16) N=49: 49 * 2 * 14 / (16 * 48) = 343 / 192
    assert math.isclose(rankin_simplex_ceiling(49, 2, 16), 343.0 / 192.0, rel_tol=1e-14)
    # Overcomplete floor at K=32, r=4, d'=60: 4 * (128 - 60) / (60 * 31) = 272 / 1860
    assert math.isclose(overcomplete_overlap_floor(32, 4, 60), 272.0 / 1860.0, rel_tol=1e-14)
    # Undercomplete Kr <= d has 0.0 overlap floor
    assert overcomplete_overlap_floor(15, 4, 60) == 0.0


def test_readonly_grassmannian_record_and_wall_h3_guards() -> None:
    """16-2-49.txt passes Wall H3; 2r >= m records (8-4-32, 6-3-17) are rejected."""
    p_16 = DEFAULT_RECORDS_DIR / "16-2-49.txt"
    assert p_16.is_file(), f"Bundled CC0-1.0 seed missing: {p_16}"

    frames, metrics, sha = load_grassmannian_record(p_16, m=16, r=2, require_spectral_safe=True)
    assert frames.shape == (49, 16, 2)
    assert len(sha) == 64
    assert metrics.rankin_efficiency >= 0.9999
    assert metrics.max_spec < 0.463

    # Wall H3 must reject 2r >= m records with max_spec = 1.0000
    for name, m_dim, r_dim in [("8-4-32.txt", 8, 4), ("6-3-17.txt", 6, 3)]:
        p_bad = DEFAULT_RECORDS_DIR / name
        if p_bad.is_file():
            with pytest.raises(ValueError, match="Wall H3 violation"):
                load_grassmannian_record(p_bad, m=m_dim, r=r_dim, require_spectral_safe=True)


def test_kronecker_lift_exact_invariance() -> None:
    """Kronecker lift U_i (x) I_b preserves normalized chordal distance and max_spec."""
    p_16 = DEFAULT_RECORDS_DIR / "16-2-49.txt"
    assert p_16.is_file(), f"Bundled CC0-1.0 seed missing: {p_16}"

    seed_frames, m_base, _ = load_grassmannian_record(p_16, m=16, r=2, require_spectral_safe=True)
    lifted_b2 = kronecker_lift_frames(seed_frames, b=2)
    m_b2 = measure_packing(lifted_b2)
    assert math.isclose(m_b2.min_dc2 / 4.0, m_base.min_dc2 / 2.0, abs_tol=1e-13)
    assert math.isclose(m_b2.max_spec, m_base.max_spec, abs_tol=1e-13)

    # Full GQA d_kv=128 tile (b=8 -> Gr(16, 128) N=49)
    bank = build_kronecker_lifted_bank(k=49, target_r=16, d_prime=128)
    assert bank.frames_ambient.shape == (49, 128, 16)
    assert bank.metrics.max_spec < 0.463
    assert math.isclose(bank.metrics.min_dc2 / 16.0, m_base.min_dc2 / 2.0, abs_tol=1e-12)


def test_riemannian_packer_safety_nullspace_and_rankin() -> None:
    """Direct Riemannian packer achieves >=98% Rankin, max_spec<0.50, and 0.0 safety leak."""
    rng = np.random.default_rng(7)
    sb = SafetyFiberBasis.from_u_safe(mezzadri_qr(rng.standard_normal((64, 4))))
    bank = pack_grassmann_riemannian(
        k=32, r=4, d_prime=60, safety_basis=sb, n_iters=180, lambda_spec=0.65, seed=7
    )
    assert bank.frames_ambient.shape == (32, 64, 4)
    assert bank.metrics.rankin_efficiency >= 0.98
    assert bank.metrics.max_spec < 0.50
    # Zero leakage into safety subspace for every single anchor frame
    for i in range(32):
        assert sb.safety_leak_norm(bank.frames_ambient[i]) <= 1e-12
        # Orthonormal frame check
        gram = bank.frames_ambient[i].T @ bank.frames_ambient[i]
        assert float(np.linalg.norm(gram - np.eye(4), ord="fro")) <= 1e-12


def test_cayley_orthogonality_and_retractions() -> None:
    """Cayley transform Q = (I-A)(I+A)^-1 and Wen-Yin/QR retractions preserve Stiefel manifold."""
    rng = np.random.default_rng(42)
    m = rng.standard_normal((8, 8))
    skew = m - m.T
    q = cayley_orthogonal_matrix(skew)
    assert float(np.linalg.norm(q.T @ q - np.eye(8), ord="fro")) <= 1e-13

    u = mezzadri_qr(rng.standard_normal((32, 4)))
    g = rng.standard_normal((32, 4))
    u_cay = cayley_retract(u, g, step=0.25)
    u_qr = qr_retract(u, g, step=0.25)
    assert float(np.linalg.norm(u_cay.T @ u_cay - np.eye(4), ord="fro")) <= 1e-12
    assert float(np.linalg.norm(u_qr.T @ u_qr - np.eye(4), ord="fro")) <= 1e-12


def test_gtr_projection_separation_certificate_and_olora_exhaustion() -> None:
    """GTR projection obeys d_c <= tau, Lean T2 lower bound, and 0.0 safety leak."""
    rng = np.random.default_rng(99)
    d, r_s, r, d_in = 36, 4, 4, 20
    d_prime = d - r_s  # 32 -> 8 orthogonal slots max
    k = 16  # 2x overcomplete
    sb = SafetyFiberBasis.from_u_safe(mezzadri_qr(rng.standard_normal((d, r_s))))
    bank = pack_grassmann_riemannian(k=k, r=r, d_prime=d_prime, safety_basis=sb, n_iters=140)

    # Test single-frame GTR ball projection + Procrustes alignment
    u_anchor = bank.frames_ambient[0]
    u_cand = sb.deflate_frame(rng.standard_normal((d, r)))
    tau = 0.25 * bank.d_min
    u_proj = project_to_gtr_ball(u_cand, u_anchor, tau=tau, safety_basis=sb)
    assert chordal_distance(u_proj, u_anchor) <= tau + 1e-11
    assert sb.safety_leak_norm(u_proj) <= 1e-12

    aligned = procrustes_align(u_anchor, u_cand)
    assert chordal_distance_sq(aligned, u_anchor) <= 1e-12

    # Build tasks including 2 adversarial safety-colliding tasks (90% in U_safe, 10% in U_perp)
    targets = np.empty((k, d, d_in), dtype=np.float64)
    for t in range(k - 2):
        w = sb.deflate_column_matrix(rng.standard_normal((d, d_in)))
        targets[t] = w / float(np.linalg.norm(w, ord="fro"))
    for t in range(k - 2, k):
        w = 0.90 * (sb.u_safe @ rng.standard_normal((r_s, d_in))) + 0.10 * sb.deflate_column_matrix(
            rng.standard_normal((d, d_in))
        )
        targets[t] = w / float(np.linalg.norm(w, ord="fro"))

    # Slot assignment returns valid permutation
    raw_frames = np.stack(
        [mezzadri_qr(sb.deflate_column_matrix(targets[t])[:, :r]) for t in range(k)]
    )
    assign = assign_tasks_to_slots(raw_frames, bank.frames_ambient)
    assert len(set(assign.slot_indices)) == k

    # Fit single GTR adapter
    fit = fit_gtr_stella_adapter(targets[0], u_anchor, tau=tau, safety_basis=sb)
    assert fit.anchor_dist_dc <= tau + 1e-11
    assert fit.safety_leak <= 1e-12

    # Full Gr-Merge vs baselines
    res_gtr = gr_merge_adapters(targets, bank, safety_basis=sb, tau_ratio=0.25)
    assert res_gtr.post_min_dc2 >= res_gtr.certified_lb_dc2 - 1e-9
    assert res_gtr.safety_leak_max <= 1e-12
    assert res_gtr.dead_task_count == 0

    res_olora = merge_olora_osf(targets, r=r, safety_basis=sb)
    assert res_olora.dead_task_count >= k - (d_prime // r)
    assert res_olora.safety_leak_max <= 1e-12

    res_lora = merge_task_arithmetic(targets, r=r, safety_basis=sb)
    assert res_lora.safety_leak_max > 0.5  # adversarial tasks leak into U_safe

    res_ties = merge_ties(targets, r=r, safety_basis=sb)
    res_dare = merge_dare(targets, r=r, safety_basis=sb)
    assert res_ties.safety_leak_max > 0.5
    assert res_dare.safety_leak_max > 0.5
