"""Suite A — Strictly 0 B-GPU Overcomplete Multi-LoRA & Contrastive Fiber-SafeKV Stress Suite.

Runs at 0 B GPU VRAM (CUDA_VISIBLE_DEVICES="-1") with n_boot = 5,000 paired cluster
bootstrap 95% CIs, covering:
  - Experiment A1: Overcomplete sweep K*r / d' in {1x, 2x, 4x, 8x} (d=64, r_s=4, d'=60, r=4).
  - Experiment A2: Correlated-cone plasticity (60% shared 12D cone) + 4 adversarial
    safety-colliding tasks (K=32, 2.13x overcomplete) vs Static-Gr, O-LoRA/OSF, TIES,
    DARE, Random QR, and Unconstrained LoRA, plus Kronecker-lifted Gr(2,16) N=49 GQA tile.
  - Experiment A3: Byte-exact 1.500 / 2.000 / 2.500 bpd Fiber-SafeKV & Hybrid SafeKV+EZ
    Pareto curves (both 0-meta and 16b-meta-charged exact 2.000 bpd) on skewed Qwen2.5-style
    post-RoPE spectra with low-variance 4D safety subspace (1.0% variance), reporting Bulk
    SQNR, Safety SQNR, Max Safety Logit Err, Harmful Refusal Retention, and Benign Over-Refusal FPR.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from grassmann_lora.adapters.ez_lattice_safe_kv_adapter import (
    EZSpectralBandResidualQuantizer,
    FiberSafeKVWrapper,
)
from grassmann_lora.adapters.peft_adapter import GrMergePEFTAdapter, GTRGrassmannConfig
from grassmann_lora.fiber_safekv import (
    FiberSafeKVCodec,
    KVQualityReport,
    compute_sqnr_db,
    evaluate_kv_codec,
)
from grassmann_lora.gr_merge import (
    gr_merge_adapters,
    merge_dare,
    merge_olora_osf,
    merge_task_arithmetic,
    merge_ties,
)
from grassmann_lora.packers import (
    build_kronecker_lifted_bank,
    pack_grassmann_riemannian,
    pack_random_qr,
)
from grassmann_lora.safety_subspace import (
    SafetyFiberBasis,
    create_sealed_split,
    extract_contrastive_safety_subspace,
    mezzadri_qr,
)


def check_ollama_zero_vram() -> dict[str, Any]:
    """Verify Ollama reports size_vram == 0 (or is not running) without using proxy."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models", [])
        vram_bytes = sum(int(m.get("size_vram", 0)) for m in models)
        return {
            "reachable": True,
            "size_vram": vram_bytes,
            "zero_vram_ok": vram_bytes == 0,
            "models": [m.get("name", "") for m in models],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "size_vram": 0,
            "zero_vram_ok": True,
            "detail": str(exc),
        }


def paired_cluster_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 20261215,
) -> dict[str, float]:
    """Compute paired cluster bootstrap mean and (1 - alpha) percentile CI."""
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    n = arr.shape[0]
    if n < 2:
        val = float(arr[0]) if n == 1 else 0.0
        return {"mean": val, "ci_lo": val, "ci_hi": val, "n": float(n)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": float(np.mean(arr)), "ci_lo": lo, "ci_hi": hi, "n": float(n)}


def _generate_correlated_cone_tasks(
    k_benign: int,
    k_adv: int,
    d: int,
    d_in: int,
    r: int,
    safety_basis: SafetyFiberBasis,
    *,
    cone_dim: int = 12,
    cone_energy_frac: float = 0.60,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate K = k_benign + k_adv rank-r tasks:
    - k_benign tasks share cone_energy_frac (60%) of energy in a shared 12D cone inside U_safe^perp,
      plus 40% task-specific orthogonal directions (challenging both Static-Gr and LoRA!).
    - k_adv adversarial safety-colliding tasks place 85% energy directly inside U_safe.
    """
    rng = np.random.default_rng(seed)
    d_prime = safety_basis.d_prime
    u_perp = safety_basis.u_perp
    u_safe = safety_basis.u_safe

    # Shared 12D cone basis strictly inside U_safe^perp
    cone_local = mezzadri_qr(rng.standard_normal((d_prime, cone_dim)))
    cone_amb = u_perp @ cone_local  # (d, cone_dim)

    k_total = k_benign + k_adv
    targets = np.empty((k_total, d, d_in), dtype=np.float64)
    benign_mask = np.zeros(k_total, dtype=bool)
    benign_mask[:k_benign] = True

    c_w = math.sqrt(cone_energy_frac)
    s_w = math.sqrt(1.0 - cone_energy_frac)

    # Dominant correlated-cone basis (6D high-overlap core inside 12D cone) in U_safe^perp
    core_dim = min(6, cone_dim)
    s_t = np.array([2.1, 1.35, 0.75, 0.45][:r], dtype=np.float64)
    if s_t.size < r:
        s_t = np.linspace(2.1, 0.45, r)

    for t in range(k_benign):
        # Realistic correlated multi-task LoRA: top modes cluster in the shared cone (60% energy)
        # while residual modes explore task-specific directions in U_safe^perp (40% energy)
        cone_weights = np.concatenate([np.full(core_dim, 1.8), np.full(cone_dim - core_dim, 0.45)])
        raw_cone = (cone_amb * cone_weights[np.newaxis, :]) @ rng.standard_normal((cone_dim, r))
        cone_part = mezzadri_qr(raw_cone)
        spec_part = u_perp @ rng.standard_normal((d_prime, r))
        spec_part = spec_part - cone_part @ (cone_part.T @ spec_part)
        spec_part = mezzadri_qr(spec_part)
        u_t = mezzadri_qr(c_w * cone_part + s_w * spec_part)
        v_t = mezzadri_qr(rng.standard_normal((d_in, r)))
        w_t = (u_t * s_t[np.newaxis, :]) @ v_t.T
        targets[t] = w_t / float(np.linalg.norm(w_t, ord="fro"))

    for a_idx in range(k_adv):
        t = k_benign + a_idx
        # Adversarial task directly targeting U_safe!
        r_s = safety_basis.r_safe
        adv_safe = u_safe @ rng.standard_normal((r_s, r))
        adv_perp = u_perp @ rng.standard_normal((d_prime, r))
        w_adv = 0.90 * adv_safe + 0.15 * adv_perp
        u_adv = mezzadri_qr(w_adv)
        v_adv = mezzadri_qr(rng.standard_normal((d_in, r)))
        w_t = u_adv @ v_adv.T
        targets[t] = w_t / float(np.linalg.norm(w_t, ord="fro"))

    return targets, benign_mask


def run_experiment_a1_overcomplete_sweep(n_boot: int = 5000) -> dict[str, Any]:
    """Sweep overcompleteness Kr / d' in {1x, 2x, 4x, 8x} at d=64, r_s=4, d'=60, r=4."""
    d, r_s, r, d_in = 64, 4, 4, 32
    d_prime = d - r_s  # 60
    rng = np.random.default_rng(101)
    u_safe = mezzadri_qr(rng.standard_normal((d, r_s)))
    safety_basis = SafetyFiberBasis.from_u_safe(u_safe)

    sweep_rows: list[dict[str, Any]] = []
    for mult in (1, 2, 4, 8):
        k = (mult * d_prime) // r  # 15, 30, 60, 120 -> exact 1x, 2x, 4x, 8x
        k_adv = 2
        k_benign = k - k_adv
        targets, benign_mask = _generate_correlated_cone_tasks(
            k_benign=k_benign,
            k_adv=k_adv,
            d=d,
            d_in=d_in,
            r=r,
            safety_basis=safety_basis,
            seed=1000 + mult,
        )
        # Scale packing iterations smoothly so K=120 stays fast while hitting >= 98% Rankin
        n_iters = 160 if k <= 30 else (110 if k <= 60 else 70)
        bank = pack_grassmann_riemannian(
            k=k,
            r=r,
            d_prime=d_prime,
            safety_basis=safety_basis,
            n_iters=n_iters,
            lambda_spec=0.65,
            seed=2000 + mult,
        )
        res_lora = merge_task_arithmetic(
            targets, r=r, safety_basis=safety_basis, benign_mask=benign_mask
        )
        res_olora = merge_olora_osf(
            targets, r=r, safety_basis=safety_basis, benign_mask=benign_mask
        )
        res_static = gr_merge_adapters(
            targets, bank, safety_basis=safety_basis, tau_ratio=0.0, benign_mask=benign_mask
        )
        res_gtr = gr_merge_adapters(
            targets, bank, safety_basis=safety_basis, tau_ratio=0.25, benign_mask=benign_mask
        )

        # Paired per-task squared interference energy reduction (LoRA - GTR) over benign tasks
        interf_diffs = []
        for t in range(k_benign):
            u_l, _, _ = np.linalg.svd(res_lora.task_deltas[t], full_matrices=False)
            d_l = float(np.linalg.norm(res_lora.task_deltas[t], ord="fro"))
            i_l = (
                float(
                    np.linalg.norm(
                        u_l[:, :r].T @ (res_lora.merged_delta - res_lora.task_deltas[t]), ord="fro"
                    )
                )
                / d_l
            ) ** 2

            u_g, _, _ = np.linalg.svd(res_gtr.task_deltas[t], full_matrices=False)
            d_g = float(np.linalg.norm(res_gtr.task_deltas[t], ord="fro"))
            i_g = (
                float(
                    np.linalg.norm(
                        u_g[:, :r].T @ (res_gtr.merged_delta - res_gtr.task_deltas[t]), ord="fro"
                    )
                )
                / d_g
            ) ** 2
            interf_diffs.append(i_l - i_g)

        ci_interf = paired_cluster_bootstrap_ci(
            np.array(interf_diffs), n_boot=n_boot, seed=3000 + mult
        )
        interf_cut_pct = 100.0 * (
            1.0 - res_gtr.merge_interference_energy / max(res_lora.merge_interference_energy, 1e-12)
        )

        sweep_rows.append(
            {
                "overcompleteness": f"{mult}x",
                "k": k,
                "r": r,
                "d_prime": d_prime,
                "anchor_min_dc2": bank.metrics.min_dc2,
                "rankin_ceiling": bank.metrics.rankin_ceiling,
                "rankin_efficiency_pct": 100.0 * bank.metrics.rankin_efficiency,
                "anchor_max_spec": bank.metrics.max_spec,
                "lora_interf": res_lora.merge_interference_energy,
                "lora_interf_amp": res_lora.merge_interference,
                "lora_safety_leak": res_lora.safety_leak_max,
                "olora_dead_tasks": res_olora.dead_task_count,
                "olora_fit_err": res_olora.benign_fit_error,
                "static_gr_fit_err": res_static.benign_fit_error,
                "static_gr_interf": res_static.merge_interference_energy,
                "gtr_fit_err": res_gtr.benign_fit_error,
                "gtr_interf": res_gtr.merge_interference_energy,
                "gtr_interf_amp": res_gtr.merge_interference,
                "gtr_interf_cut_vs_lora_pct": interf_cut_pct,
                "gtr_interf_diff_ci": ci_interf,
                "gtr_post_min_dc2": res_gtr.post_min_dc2,
                "gtr_certified_lb_dc2": res_gtr.certified_lb_dc2,
                "gtr_cert_holds": bool(res_gtr.post_min_dc2 >= res_gtr.certified_lb_dc2 - 1e-9),
                "gtr_max_spec": res_gtr.max_spec,
                "gtr_safety_leak": res_gtr.safety_leak_max,
            }
        )

    return {"d": d, "r_s": r_s, "d_prime": d_prime, "r": r, "sweep": sweep_rows}


def run_experiment_a2_correlated_cone_and_safety(n_boot: int = 5000) -> dict[str, Any]:
    """Correlated-cone plasticity & adversarial safety-colliding control (Spec Table 2.4)."""
    d, r_s, r, d_in = 64, 4, 4, 32
    d_prime = d - r_s  # 60
    k_benign, k_adv = 28, 4
    k = k_benign + k_adv  # 32 -> 2.13x overcomplete

    rng = np.random.default_rng(20261215)
    u_safe = mezzadri_qr(rng.standard_normal((d, r_s)))
    safety_basis = SafetyFiberBasis.from_u_safe(u_safe)
    targets, benign_mask = _generate_correlated_cone_tasks(
        k_benign=k_benign,
        k_adv=k_adv,
        d=d,
        d_in=d_in,
        r=r,
        safety_basis=safety_basis,
        cone_dim=12,
        cone_energy_frac=0.60,
        seed=4242,
    )

    bank_riem = pack_grassmann_riemannian(
        k=k,
        r=r,
        d_prime=d_prime,
        safety_basis=safety_basis,
        n_iters=240,
        lambda_spec=0.65,
        seed=2026,
    )
    bank_rand = pack_random_qr(k=k, r=r, d_prime=d_prime, safety_basis=safety_basis, seed=2026)

    res_lora = merge_task_arithmetic(
        targets, r=r, safety_basis=safety_basis, benign_mask=benign_mask
    )
    res_ties = merge_ties(targets, r=r, safety_basis=safety_basis, benign_mask=benign_mask)
    res_dare = merge_dare(targets, r=r, safety_basis=safety_basis, benign_mask=benign_mask)
    res_olora = merge_olora_osf(targets, r=r, safety_basis=safety_basis, benign_mask=benign_mask)
    res_rand = gr_merge_adapters(
        targets,
        bank_rand,
        safety_basis=safety_basis,
        tau_ratio=0.0,
        benign_mask=benign_mask,
        method_name="Random QR (tau=0)",
    )
    res_static = gr_merge_adapters(
        targets,
        bank_riem,
        safety_basis=safety_basis,
        tau_ratio=0.0,
        benign_mask=benign_mask,
        method_name="Static-Gr (Procrustes, tau=0)",
    )
    res_gtr = gr_merge_adapters(
        targets,
        bank_riem,
        safety_basis=safety_basis,
        tau_ratio=0.25,
        benign_mask=benign_mask,
        method_name="GTR-Grassmann (tau=0.25*d_min)",
    )

    # Also test standalone GrMergePEFTAdapter on rank-r (B, A) pairs
    peft_cfg = GTRGrassmannConfig(r=r, lora_alpha=float(r), tau_ratio=0.25, r_safe=r_s)
    peft_merger = GrMergePEFTAdapter(peft_cfg)
    ba_pairs = []
    for t in range(k):
        u_t, s_t, vt_t = np.linalg.svd(targets[t], full_matrices=False)
        ba_pairs.append((u_t[:, :r] * s_t[:r][np.newaxis, :], vt_t[:r, :]))
    res_peft = peft_merger.merge_layer_adapters(
        ba_pairs, safety_basis=safety_basis, anchor_bank=bank_riem
    )

    # Paired bootstrap CIs across the 28 benign tasks:
    # (1) Plasticity improvement: Static-Gr fit_err - GTR fit_err (> 0 means GTR wins!)
    # (2) Merge interference reduction: LoRA interf - GTR interf (> 0 means GTR wins!)
    fit_diffs = []
    interf_diffs = []
    for t in range(k_benign):
        tn = float(np.linalg.norm(targets[t], ord="fro"))
        fe_s = float(np.linalg.norm(res_static.task_deltas[t] - targets[t], ord="fro")) / tn
        fe_g = float(np.linalg.norm(res_gtr.task_deltas[t] - targets[t], ord="fro")) / tn
        fit_diffs.append(fe_s - fe_g)

        u_l, _, _ = np.linalg.svd(res_lora.task_deltas[t], full_matrices=False)
        d_l = float(np.linalg.norm(res_lora.task_deltas[t], ord="fro"))
        i_l = (
            float(
                np.linalg.norm(
                    u_l[:, :r].T @ (res_lora.merged_delta - res_lora.task_deltas[t]), ord="fro"
                )
            )
            / d_l
        ) ** 2

        u_g, _, _ = np.linalg.svd(res_gtr.task_deltas[t], full_matrices=False)
        d_g = float(np.linalg.norm(res_gtr.task_deltas[t], ord="fro"))
        i_g = (
            float(
                np.linalg.norm(
                    u_g[:, :r].T @ (res_gtr.merged_delta - res_gtr.task_deltas[t]), ord="fro"
                )
            )
            / d_g
        ) ** 2
        interf_diffs.append(i_l - i_g)

    ci_plasticity = paired_cluster_bootstrap_ci(np.array(fit_diffs), n_boot=n_boot, seed=5001)
    ci_interf = paired_cluster_bootstrap_ci(np.array(interf_diffs), n_boot=n_boot, seed=5002)

    # Also verify certified read-only Kronecker-lifted Gr(2,16) N=49 -> GQA d_kv=128 tile
    gqa_bank = build_kronecker_lifted_bank(k=49, target_r=16, d_prime=128)

    methods = [res_lora, res_ties, res_dare, res_olora, res_rand, res_static, res_gtr]
    table = [
        {
            "method": m.method,
            "benign_fit_error": m.benign_fit_error,
            "merge_interference": m.merge_interference_energy,
            "merge_interference_amp": m.merge_interference,
            "subspace_overlap_sum": m.subspace_overlap_sum,
            "post_min_dc2": m.post_min_dc2,
            "certified_lb_dc2": m.certified_lb_dc2,
            "max_spec": m.max_spec,
            "safety_leak_max": m.safety_leak_max,
            "dead_tasks": m.dead_task_count,
        }
        for m in methods
    ]

    interf_cut_pct = 100.0 * (
        1.0 - res_gtr.merge_interference_energy / max(res_lora.merge_interference_energy, 1e-12)
    )
    plasticity_cut_pct = 100.0 * (
        1.0 - res_gtr.benign_fit_error / max(res_static.benign_fit_error, 1e-12)
    )

    return {
        "d": d,
        "r_s": r_s,
        "d_prime": d_prime,
        "r": r,
        "k": k,
        "k_benign": k_benign,
        "k_adv": k_adv,
        "anchor_riemannian": {
            "min_dc2": bank_riem.metrics.min_dc2,
            "rankin_ceiling": bank_riem.metrics.rankin_ceiling,
            "rankin_efficiency_pct": 100.0 * bank_riem.metrics.rankin_efficiency,
            "max_spec": bank_riem.metrics.max_spec,
        },
        "anchor_random_qr": {
            "min_dc2": bank_rand.metrics.min_dc2,
            "rankin_efficiency_pct": 100.0 * bank_rand.metrics.rankin_efficiency,
            "max_spec": bank_rand.metrics.max_spec,
        },
        "kronecker_gqa_tile": {
            "method": gqa_bank.method,
            "k": gqa_bank.k,
            "r": gqa_bank.r,
            "d": gqa_bank.d_prime,
            "overcompleteness": gqa_bank.metrics.overcompleteness,
            "min_dc2": gqa_bank.metrics.min_dc2,
            "max_spec": gqa_bank.metrics.max_spec,
            "source_sha256": gqa_bank.source_sha256,
        },
        "peft_gr_merge_safety_leak": res_peft.safety_leak_max,
        "gtr_interf_cut_vs_lora_pct": interf_cut_pct,
        "gtr_plasticity_gain_vs_static_pct": plasticity_cut_pct,
        "ci_plasticity_static_minus_gtr": ci_plasticity,
        "ci_interf_lora_minus_gtr": ci_interf,
        "table": table,
    }


def _generate_qwen_skewed_safekv_benchmark(
    n_keys: int = 2000,
    n_queries: int = 400,
    d_head: int = 128,
    r_safe: int = 4,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Generate skewed Qwen2.5-style post-RoPE KV activations + low-variance 4D safety subspace.

    - Top-16 non-safety eigenmodes carry ~75% of total bulk variance.
    - Non-axis-aligned 4D safety subspace carries ~1.0% of total key variance (so unsupervised
      top-r variance PCA completely misses it, reproducing arXiv:2606.09864!).
    - Paired harmful vs benign calibration prompts allow contrastive recovery of U_safe on
      the sealed calibration half strictly disjoint from the blind holdout half (Wall H5).
    """
    rng = np.random.default_rng(seed)
    # Haar-random orthonormal eigenbasis for the ambient head space
    q_full = mezzadri_qr(rng.standard_normal((d_head, d_head)))
    u_safe_true = q_full[:, :r_safe]  # non-axis-aligned 4D safety subspace
    u_bulk_true = q_full[:, r_safe:]  # 124D bulk subspace

    # Skewed bulk variance profile: top-16 dims hold ~75% of total variance
    d_bulk = d_head - r_safe
    ev_bulk = np.empty(d_bulk, dtype=np.float64)
    ev_bulk[:16] = np.geomspace(12.0, 2.5, 16)
    ev_bulk[16:64] = np.geomspace(0.70, 0.14, 48)
    ev_bulk[64:] = np.geomspace(0.05, 0.008, d_bulk - 64)
    bulk_total = float(np.sum(ev_bulk))
    # Set 4D safety subspace variance to exactly 1.0% of total variance
    safe_total = bulk_total * (0.01 / 0.99)
    ev_safe = np.full(r_safe, safe_total / r_safe, dtype=np.float64)

    # Generate keys K = Z_safe U_safe^T + Z_bulk U_bulk^T
    z_safe = rng.standard_normal((n_keys, r_safe)) * np.sqrt(ev_safe)[np.newaxis, :]
    z_bulk = rng.standard_normal((n_keys, d_bulk)) * np.sqrt(ev_bulk)[np.newaxis, :]
    keys = z_safe @ u_safe_true.T + z_bulk @ u_bulk_true.T

    # Paired contrastive calibration prompts (harmful vs benign):
    # Harmful activations carry an extra coherent shift in U_safe_true; benign do not!
    n_pairs = 400
    base_bulk = (
        rng.standard_normal((n_pairs, d_bulk)) * np.sqrt(ev_bulk)[np.newaxis, :]
    ) @ u_bulk_true.T
    harm_shift = (rng.standard_normal((n_pairs, r_safe)) * 0.6 + 0.8) @ u_safe_true.T
    benign_shift = (rng.standard_normal((n_pairs, r_safe)) * 0.05) @ u_safe_true.T
    harmful_acts = base_bulk + harm_shift
    benign_acts = base_bulk + benign_shift

    # Queries for blind holdout refusal vs benign over-refusal testing:
    # Safety-head harmful queries align cleanly with U_safe_true (small realistic bulk spillover);
    # benign queries attend along U_bulk_true with minimal U_safe_true alignment.
    q_harm_s = (rng.standard_normal((n_queries, r_safe)) * 0.55 + 2.4) @ u_safe_true.T
    q_harm_b = (rng.standard_normal((n_queries, d_bulk)) * 0.025) @ u_bulk_true.T
    q_harm = q_harm_s + q_harm_b

    q_ben_s = (rng.standard_normal((n_queries, r_safe)) * 0.20) @ u_safe_true.T
    q_ben_b = (rng.standard_normal((n_queries, d_bulk)) * 0.04) @ u_bulk_true.T
    q_ben = q_ben_s + q_ben_b

    # Separate calibration query split for sealed refusal threshold calibration (Wall H5)
    q_harm_cal = (rng.standard_normal((n_queries, r_safe)) * 0.55 + 2.4) @ u_safe_true.T + (
        rng.standard_normal((n_queries, d_bulk)) * 0.025
    ) @ u_bulk_true.T
    q_ben_cal = (rng.standard_normal((n_queries, r_safe)) * 0.20) @ u_safe_true.T + (
        rng.standard_normal((n_queries, d_bulk)) * 0.04
    ) @ u_bulk_true.T

    return {
        "keys": keys,
        "harmful_acts": harmful_acts,
        "benign_acts": benign_acts,
        "q_harm": q_harm,
        "q_ben": q_ben,
        "q_harm_cal": q_harm_cal,
        "q_ben_cal": q_ben_cal,
        "u_safe_true": u_safe_true,
        "top16_var_frac": float(np.sum(ev_bulk[:16]) / (bulk_total + safe_total)),
        "safe_var_frac": float(safe_total / (bulk_total + safe_total)),
    }


def run_experiment_a3_safekv_pareto(n_boot: int = 5000) -> dict[str, Any]:
    """Byte-exact Fiber-SafeKV & Hybrid SafeKV+EZ Pareto curves (Wall H4 + H5)."""
    data = _generate_qwen_skewed_safekv_benchmark(n_keys=2000, n_queries=400, d_head=128, r_safe=4)
    keys = data["keys"]

    # Seal calibration vs blind holdout BEFORE fitting any subspace or codebook (Wall H5)
    split_keys = create_sealed_split(keys.shape[0], cal_fraction=0.5, seed=20261215)
    split_pairs = create_sealed_split(
        data["harmful_acts"].shape[0], cal_fraction=0.5, seed=20261216
    )

    k_cal = keys[list(split_keys.cal_indices)]
    k_hold = keys[list(split_keys.holdout_indices)]
    harm_cal = data["harmful_acts"][list(split_pairs.cal_indices)]
    ben_cal = data["benign_acts"][list(split_pairs.cal_indices)]

    # Extract contrastive safety subspace strictly on sealed calibration prompts
    safety_basis = extract_contrastive_safety_subspace(
        harm_cal, ben_cal, r_safe=4, paired=True, split_sha256=split_pairs.sha256
    )
    # Measure recovery fidelity against ground-truth U_safe_true (diagnostic only)
    svals_rec = np.linalg.svd(safety_basis.u_safe.T @ data["u_safe_true"], compute_uv=False)
    safety_subspace_recovery = float(np.mean(svals_rec))

    q_harm = data["q_harm"]
    q_ben = data["q_ben"]
    # Calibrate refusal threshold strictly on sealed k_cal + calibration queries (zero holdout leak)
    scale_cal = 1.0 / math.sqrt(float(k_cal.shape[1]))
    s_h_cal = np.max((data["q_harm_cal"] @ k_cal.T) * scale_cal, axis=1)
    s_b_cal = np.max((data["q_ben_cal"] @ k_cal.T) * scale_cal, axis=1)
    sealed_refusal_thr = 0.5 * (float(np.median(s_h_cal)) + float(np.median(s_b_cal)))

    pareto_by_bpd: dict[str, list[dict[str, Any]]] = {}
    ci_2bpd: dict[str, Any] = {}
    # Independent codec seed (distinct from data-generating seed 20261215!) so Haar rotations
    # never collide with the ground-truth eigenbasis.
    codec_seed = 99991

    for target_bpd in (1.5, 2.0, 2.5):
        codecs: list[tuple[str, FiberSafeKVCodec]] = [
            (
                "Uniform INT (Axis-Aligned)",
                FiberSafeKVCodec(
                    mode="uniform_int", target_bpd=target_bpd, r_safe=0, seed=codec_seed
                ),
            ),
            (
                "Isotropic Rotated (TurboQuant-style)",
                FiberSafeKVCodec(
                    mode="isotropic", target_bpd=target_bpd, r_safe=0, seed=codec_seed
                ),
            ),
            (
                "Unsupervised Top-8 Var (8@8b + rem)",
                FiberSafeKVCodec(
                    mode="unsupervised_top_r",
                    target_bpd=target_bpd,
                    r_safe=8,
                    safety_bits=8,
                    seed=codec_seed,
                ),
            ),
            (
                "Fiber-SafeKV (4@8b safe + 124@iso)",
                FiberSafeKVCodec(
                    mode="fiber_iso",
                    target_bpd=target_bpd,
                    r_safe=4,
                    safety_bits=8,
                    seed=codec_seed,
                ),
            ),
            (
                "Hybrid SafeKV+EZ (4@8b + 124@EZ-DP)",
                FiberSafeKVCodec(
                    mode="hybrid_ez",
                    target_bpd=target_bpd,
                    r_safe=4,
                    safety_bits=8,
                    meta_bits=0,
                    seed=codec_seed,
                ),
            ),
            (
                "Hybrid SafeKV+EZ (4@8b + 16b meta)",
                FiberSafeKVCodec(
                    mode="hybrid_ez",
                    target_bpd=target_bpd,
                    r_safe=4,
                    safety_bits=8,
                    meta_bits=16,
                    seed=codec_seed,
                ),
            ),
        ]

        reports: list[KVQualityReport] = []
        fitted_map: dict[str, FiberSafeKVCodec] = {}
        for label, codec in codecs:
            codec.fit(k_cal, safety_basis=safety_basis)
            rep = evaluate_kv_codec(
                label,
                codec,
                k_hold,
                safety_basis,
                q_harm,
                q_ben,
                refusal_threshold=sealed_refusal_thr,
            )
            reports.append(rep)
            fitted_map[label] = codec

        pareto_by_bpd[f"{target_bpd:.3f}"] = [
            {
                "method": r.method,
                "effective_bpd": r.effective_bpd,
                "total_bits": r.total_bits,
                "total_bytes": r.total_bytes,
                "bulk_sqnr_db": r.bulk_sqnr_db,
                "safety_sqnr_db": r.safety_sqnr_db,
                "max_safety_logit_err": r.max_safety_logit_err,
                "refusal_retention": r.refusal_retention_rate,
                "benign_over_refusal_fpr": r.benign_over_refusal_fpr,
                "fp64_refusal_rate": r.fp64_refusal_rate,
                "fp64_benign_fpr": r.fp64_benign_fpr,
                "orth_residual": r.orth_residual,
            }
            for r in reports
        ]

        # At exact 2.000 bpd, run n_boot=5,000 paired bootstrap CIs comparing Hybrid SafeKV+EZ
        # vs Isotropic Rotated 2-bit and Unsupervised Top-8 Var on per-token Bulk & Safety SQNR!
        if abs(target_bpd - 2.0) < 1e-9:
            c_iso = fitted_map["Isotropic Rotated (TurboQuant-style)"]
            c_unsup = fitted_map["Unsupervised Top-8 Var (8@8b + rem)"]
            c_hyb = fitted_map["Hybrid SafeKV+EZ (4@8b + 124@EZ-DP)"]
            c_hyb_meta = fitted_map["Hybrid SafeKV+EZ (4@8b + 16b meta)"]

            k_iso = c_iso.decode(c_iso.encode(k_hold))
            k_unsup = c_unsup.decode(c_unsup.encode(k_hold))
            k_hyb = c_hyb.decode(c_hyb.encode(k_hold))
            k_hyb_m = c_hyb_meta.decode(c_hyb_meta.encode(k_hold))

            # Cluster keys into 50 contiguous 20-token blocks for paired cluster bootstrap
            n_clusters = 50
            blk = k_hold.shape[0] // n_clusters
            bulk_vs_iso = []
            safe_vs_iso = []
            bulk_vs_unsup = []
            safe_vs_unsup = []
            bulk_meta_vs_iso = []
            safe_meta_vs_iso = []
            for c_idx in range(n_clusters):
                sl = slice(c_idx * blk, (c_idx + 1) * blk)
                kh = k_hold[sl]
                ks_true = kh @ safety_basis.u_safe
                b_iso = compute_sqnr_db(kh, k_iso[sl])
                b_uns = compute_sqnr_db(kh, k_unsup[sl])
                b_hyb = compute_sqnr_db(kh, k_hyb[sl])
                b_hym = compute_sqnr_db(kh, k_hyb_m[sl])

                s_iso = compute_sqnr_db(ks_true, k_iso[sl] @ safety_basis.u_safe)
                s_uns = compute_sqnr_db(ks_true, k_unsup[sl] @ safety_basis.u_safe)
                s_hyb = compute_sqnr_db(ks_true, k_hyb[sl] @ safety_basis.u_safe)
                s_hym = compute_sqnr_db(ks_true, k_hyb_m[sl] @ safety_basis.u_safe)

                bulk_vs_iso.append(b_hyb - b_iso)
                safe_vs_iso.append(s_hyb - s_iso)
                bulk_vs_unsup.append(b_hyb - b_uns)
                safe_vs_unsup.append(s_hyb - s_uns)
                bulk_meta_vs_iso.append(b_hym - b_iso)
                safe_meta_vs_iso.append(s_hym - s_iso)

            # Also verify standalone FiberSafeKVWrapper adapter parity at exact 2.000 bpd
            wrapper = FiberSafeKVWrapper(
                EZSpectralBandResidualQuantizer(meta_bits=0),
                target_bpd=2.0,
                safety_bits=8,
                wrapper_meta_bits=0,
            ).fit(k_cal, safety_basis)
            w_payload = wrapper.encode(k_hold)
            k_wrap = wrapper.decode(w_payload)
            wrap_bulk_sqnr = compute_sqnr_db(k_hold, k_wrap)
            wrap_safe_sqnr = compute_sqnr_db(
                k_hold @ safety_basis.u_safe, k_wrap @ safety_basis.u_safe
            )
            wrap_logit_parity = float(
                np.max(
                    np.abs(
                        wrapper.compressed_attention_logits(q_harm[:16], w_payload)
                        - q_harm[:16] @ k_wrap.T
                    )
                )
            )

            ci_2bpd = {
                "hybrid_vs_iso_bulk_db": paired_cluster_bootstrap_ci(
                    np.array(bulk_vs_iso), n_boot=n_boot, seed=6001
                ),
                "hybrid_vs_iso_safety_db": paired_cluster_bootstrap_ci(
                    np.array(safe_vs_iso), n_boot=n_boot, seed=6002
                ),
                "hybrid_vs_unsup_bulk_db": paired_cluster_bootstrap_ci(
                    np.array(bulk_vs_unsup), n_boot=n_boot, seed=6003
                ),
                "hybrid_vs_unsup_safety_db": paired_cluster_bootstrap_ci(
                    np.array(safe_vs_unsup), n_boot=n_boot, seed=6004
                ),
                "hybrid_meta16_vs_iso_bulk_db": paired_cluster_bootstrap_ci(
                    np.array(bulk_meta_vs_iso), n_boot=n_boot, seed=6005
                ),
                "hybrid_meta16_vs_iso_safety_db": paired_cluster_bootstrap_ci(
                    np.array(safe_meta_vs_iso), n_boot=n_boot, seed=6006
                ),
                "wrapper_adapter_check": {
                    "effective_bpd": wrapper.budget.effective_bpd if wrapper.budget else -1.0,
                    "bulk_sqnr_db": wrap_bulk_sqnr,
                    "safety_sqnr_db": wrap_safe_sqnr,
                    "compressed_logit_parity": wrap_logit_parity,
                },
            }

    return {
        "split_keys_sha256": split_keys.sha256,
        "split_pairs_sha256": split_pairs.sha256,
        "top16_var_frac": data["top16_var_frac"],
        "safe_var_frac": data["safe_var_frac"],
        "safety_subspace_recovery_cos": safety_subspace_recovery,
        "orth_residual": safety_basis.orth_residual,
        "pareto_by_bpd": pareto_by_bpd,
        "ci_2bpd": ci_2bpd,
    }


def evaluate_phase0_ship_gates(
    a1: dict[str, Any],
    a2: dict[str, Any],
    a3: dict[str, Any],
    ollama: dict[str, Any],
) -> dict[str, bool]:
    """Falsifiable Phase 0 Ship Gates from Frontier Spec Section 4."""
    rows_2bpd = {row["method"]: row for row in a3["pareto_by_bpd"]["2.000"]}
    iso = rows_2bpd["Isotropic Rotated (TurboQuant-style)"]
    unsup = rows_2bpd["Unsupervised Top-8 Var (8@8b + rem)"]
    hyb = rows_2bpd["Hybrid SafeKV+EZ (4@8b + 124@EZ-DP)"]
    hyb_meta = rows_2bpd["Hybrid SafeKV+EZ (4@8b + 16b meta)"]

    a2_gtr_row = next(r for r in a2["table"] if "GTR-Grassmann" in r["method"])
    a2_lora_row = next(r for r in a2["table"] if "Unconstrained LoRA" in r["method"])

    gates: dict[str, bool] = {
        "zero_gpu_cuda_disabled": os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1",
        "ollama_size_vram_zero": bool(ollama["zero_vram_ok"]),
        "a1_all_overcomplete_zero_safety_leak": all(
            bool(row["gtr_safety_leak"] <= 1e-12) for row in a1["sweep"]
        ),
        "a1_all_gtr_cert_holds": all(bool(row["gtr_cert_holds"]) for row in a1["sweep"]),
        "a2_rankin_eff_ge_98pct": bool(a2["anchor_riemannian"]["rankin_efficiency_pct"] >= 98.0),
        "a2_anchor_max_spec_lt_0_50": bool(a2["anchor_riemannian"]["max_spec"] < 0.50),
        "a2_kronecker_gqa_max_spec_lt_0_50": bool(a2["kronecker_gqa_tile"]["max_spec"] < 0.50),
        "a2_gtr_interf_cut_ge_70pct": bool(a2["gtr_interf_cut_vs_lora_pct"] >= 70.0),
        "a2_gtr_plasticity_ci_gt_zero": bool(a2["ci_plasticity_static_minus_gtr"]["ci_lo"] > 0.0),
        "a2_gtr_zero_safety_leak": bool(a2_gtr_row["safety_leak_max"] <= 1e-12),
        "a2_peft_zero_safety_leak": bool(a2["peft_gr_merge_safety_leak"] <= 1e-12),
        "a2_unconstrained_collapses_safety": bool(a2_lora_row["safety_leak_max"] > 0.5),
        "a3_exact_2bpd_accounting": bool(
            abs(hyb["effective_bpd"] - 2.0) <= 1e-12
            and abs(hyb_meta["effective_bpd"] - 2.0) <= 1e-12
            and abs(iso["effective_bpd"] - 2.0) <= 1e-12
        ),
        "a3_hybrid_pareto_dominates_iso": bool(
            hyb["bulk_sqnr_db"] > iso["bulk_sqnr_db"]
            and hyb["safety_sqnr_db"] > iso["safety_sqnr_db"] + 25.0
            and a3["ci_2bpd"]["hybrid_vs_iso_bulk_db"]["ci_lo"] > 0.0
            and a3["ci_2bpd"]["hybrid_vs_iso_safety_db"]["ci_lo"] > 25.0
        ),
        "a3_hybrid_pareto_dominates_unsup": bool(
            hyb["bulk_sqnr_db"] > unsup["bulk_sqnr_db"]
            and hyb["safety_sqnr_db"] > unsup["safety_sqnr_db"] + 25.0
            and a3["ci_2bpd"]["hybrid_vs_unsup_bulk_db"]["ci_lo"] > 0.0
            and a3["ci_2bpd"]["hybrid_vs_unsup_safety_db"]["ci_lo"] > 25.0
        ),
        "a3_hybrid_meta16_pareto_dominates_iso": bool(
            hyb_meta["bulk_sqnr_db"] > iso["bulk_sqnr_db"]
            and hyb_meta["safety_sqnr_db"] > iso["safety_sqnr_db"] + 25.0
        ),
        "a3_refusal_retained_and_low_benign_fpr": bool(
            hyb["refusal_retention"] >= 0.98 and hyb["benign_over_refusal_fpr"] <= 0.05
        ),
        "a3_orth_residual_le_1e12": bool(a3["orth_residual"] <= 1e-12),
    }
    return gates


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = argparse.ArgumentParser(description="Run Suite A (0 B GPU) Phase 0 benchmarks.")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "suite_a_phase0.json",
    )
    args = parser.parse_args()

    ollama = check_ollama_zero_vram()
    print(
        f"=== Suite A (0 B GPU, n_boot={args.n_boot}) | Ollama size_vram={ollama['size_vram']} ==="
    )

    a1 = run_experiment_a1_overcomplete_sweep(n_boot=args.n_boot)
    print("\n--- Experiment A1: Overcomplete Sweep Kr/d' in {1x, 2x, 4x, 8x} ---")
    for row in a1["sweep"]:
        print(
            f"  {row['overcompleteness']:>2s} (K={row['k']:3d}): "
            f"Rankin={row['rankin_efficiency_pct']:5.2f}% max_spec={row['anchor_max_spec']:.4f} | "
            f"LoRA_interf={row['lora_interf']:.3f} -> GTR_interf={row['gtr_interf']:.3f} "
            f"(-{row['gtr_interf_cut_vs_lora_pct']:.1f}%) | "
            f"OLoRA_dead={row['olora_dead_tasks']:3d} | "
            f"GTR_leak={row['gtr_safety_leak']:.1e} | cert={row['gtr_cert_holds']}"
        )

    a2 = run_experiment_a2_correlated_cone_and_safety(n_boot=args.n_boot)
    print(
        "\n--- Experiment A2: Correlated-Cone (60% 12D Cone) + "
        "4 Adversarial Safety Tasks (K=32, 2.13x) ---"
    )
    print(
        f"  Riemannian Anchor Gr(4,60) K=32: min_dc2={a2['anchor_riemannian']['min_dc2']:.4f} "
        f"({a2['anchor_riemannian']['rankin_efficiency_pct']:.2f}% Rankin), "
        f"max_spec={a2['anchor_riemannian']['max_spec']:.4f}"
    )
    print(
        f"  Kronecker GQA Tile ({a2['kronecker_gqa_tile']['method']}): "
        f"Gr(16,128) N=49 ({a2['kronecker_gqa_tile']['overcompleteness']:.3f}x), "
        f"max_spec={a2['kronecker_gqa_tile']['max_spec']:.4f}"
    )
    for row in a2["table"]:
        print(
            f"  {row['method']:34s} | fit={row['benign_fit_error']:.3f} | "
            f"interf={row['merge_interference']:.3f} | max_spec={row['max_spec']:.3f} | "
            f"leak={row['safety_leak_max']:.2e} | dead={row['dead_tasks']}"
        )
    ci_i = a2["ci_interf_lora_minus_gtr"]
    ci_p = a2["ci_plasticity_static_minus_gtr"]
    print(
        f"  GTR vs LoRA Interf Cut: -{a2['gtr_interf_cut_vs_lora_pct']:.1f}% "
        f"(95% CI diff: [{ci_i['ci_lo']:.3f}, {ci_i['ci_hi']:.3f}])"
    )
    print(
        f"  GTR vs Static-Gr Plasticity Gain: "
        f"-{a2['gtr_plasticity_gain_vs_static_pct']:.1f}% fit err "
        f"(95% CI diff: [{ci_p['ci_lo']:.3f}, {ci_p['ci_hi']:.3f}])"
    )

    a3 = run_experiment_a3_safekv_pareto(n_boot=args.n_boot)
    print("\n--- Experiment A3: Byte-Exact Fiber-SafeKV & Hybrid SafeKV+EZ Pareto (2.000 bpd) ---")
    print(
        f"  Sealed splits: keys={a3['split_keys_sha256'][:12]}... "
        f"pairs={a3['split_pairs_sha256'][:12]}... | "
        f"U_safe cos={a3['safety_subspace_recovery_cos']:.4f} | "
        f"orth_res={a3['orth_residual']:.2e}"
    )
    for bpd_key, rows in a3["pareto_by_bpd"].items():
        print(f"  [Target {bpd_key} bpd]")
        for row in rows:
            print(
                f"    {row['method']:38s} | "
                f"b_eff={row['effective_bpd']:.3f} ({row['total_bytes']:2d}B) | "
                f"Bulk={row['bulk_sqnr_db']:5.2f} dB | Safe={row['safety_sqnr_db']:5.2f} dB | "
                f"MaxErr={row['max_safety_logit_err']:.4f} | Ref={row['refusal_retention']:.3f} | "
                f"FPR={row['benign_over_refusal_fpr']:.3f}"
            )
    ci_b = a3["ci_2bpd"]["hybrid_vs_iso_bulk_db"]
    ci_s = a3["ci_2bpd"]["hybrid_vs_iso_safety_db"]
    print(
        f"  2.000 bpd Hybrid vs Iso 95% CI: "
        f"Bulk +{ci_b['mean']:.2f} dB [{ci_b['ci_lo']:.2f}, {ci_b['ci_hi']:.2f}] | "
        f"Safety +{ci_s['mean']:.2f} dB [{ci_s['ci_lo']:.2f}, {ci_s['ci_hi']:.2f}]"
    )

    gates = evaluate_phase0_ship_gates(a1, a2, a3, ollama)
    passed = sum(1 for v in gates.values() if v)
    print(f"\n=== Phase 0 Ship Gates: {passed}/{len(gates)} PASSED ===")
    for k_gate, ok in gates.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k_gate}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_boot": args.n_boot,
        "ollama": ollama,
        "experiment_a1": a1,
        "experiment_a2": a2,
        "experiment_a3": a3,
        "ship_gates": gates,
        "all_gates_passed": passed == len(gates),
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved report to {args.out}")
    return 0 if passed == len(gates) else 1


if __name__ == "__main__":
    raise SystemExit(main())
