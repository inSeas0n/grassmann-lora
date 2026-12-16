"""Post-Hoc Gr-Merge Re-Projection & Multi-LoRA Merging Baselines.

Implements:
  - Post-hoc Gr-Merge: takes arbitrary off-the-shelf LoRA updates {DeltaW_t},
    deflates safety subspace P_s, assigns each task to an overcomplete Grassmannian
    anchor slot via Hungarian/Procrustes matching, projects onto the certified GTR
    chordal ball B_c(Pbar_{pi(t)}, tau), and merges with exact 0.0 safety leak.
  - Baselines for Suite A & B comparisons:
      * Task Arithmetic (unconstrained sum)
      * TIES-Merging (trim + elect sign + disjoint mean)
      * DARE (random drop + rescale)
      * O-LoRA / OSF (sequential exact orthogonalization inside U_safe^perp,
        which physically exhausts ambient dimensions once K * r > d')
      * Static-Gr (frozen tau = 0 anchor slots)
      * GTR-Grassmann (tau > 0 trust-region Riemannian StelLA)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from grassmann_lora.gtr_stella import (
    assign_tasks_to_slots,
    fit_gtr_stella_adapter,
)
from grassmann_lora.packers import GrassmannAnchorBank, measure_packing
from grassmann_lora.safety_subspace import SafetyFiberBasis


@dataclass(frozen=True)
class MergeEvalMetrics:
    """Comprehensive metrics for a multi-LoRA merge over K tasks."""

    method: str
    merged_delta: np.ndarray  # (d_out, d_in)
    task_deltas: np.ndarray  # (K, d_out, d_in) projected/trained per-task updates
    benign_fit_error: float  # mean relative reconstruction error on benign tasks
    merge_interference: float  # mean ||P_t(DeltaW_merged - DeltaW_t)||_F / ||DeltaW_t||_F
    merge_interference_energy: float  # mean ||P_t(W_merged - W_t)||_F^2 / ||W_t||_F^2
    subspace_overlap_sum: float  # mean (1/r) sum_{j!=t} tr(P_t P_j) (Lean T2 cross-talk)
    post_min_dc2: float  # minimum pairwise squared chordal distance of post-training frames
    certified_lb_dc2: float  # Lean T2 certified lower bound max(0, d_min - 2*tau)^2
    max_spec: float  # worst-case pairwise spectral overlap max_{i<j} ||U_i^T U_j||_2
    safety_leak_max: float  # max_{t} ||P_s DeltaW_t||_F and ||P_s DeltaW_merged||_F
    dead_task_count: int  # tasks with zero update due to subspace exhaustion (O-LoRA/OSF)


def evaluate_merge_quality(
    method: str,
    target_deltas: np.ndarray,
    task_deltas: np.ndarray,
    merged_delta: np.ndarray,
    *,
    safety_basis: SafetyFiberBasis | None = None,
    benign_mask: np.ndarray | None = None,
    frames: np.ndarray | None = None,
    certified_lb_dc2: float = 0.0,
) -> MergeEvalMetrics:
    """Evaluate fit error, merge cross-task interference, spectral overlap, and safety leak."""
    targets = np.asarray(target_deltas, dtype=np.float64)
    deltas = np.asarray(task_deltas, dtype=np.float64)
    merged = np.asarray(merged_delta, dtype=np.float64)
    k = targets.shape[0]
    mask = np.ones(k, dtype=bool) if benign_mask is None else np.asarray(benign_mask, dtype=bool)

    fit_errs: list[float] = []
    interf_errs: list[float] = []
    interf_energies: list[float] = []
    dead = 0

    for t in range(k):
        tnorm = float(np.linalg.norm(targets[t], ord="fro"))
        dnorm = float(np.linalg.norm(deltas[t], ord="fro"))
        if dnorm <= 1e-12:
            dead += 1
        if mask[t]:
            # Benign task reconstruction error (how well adapter t captured target t)
            fit_errs.append(
                float(np.linalg.norm(deltas[t] - targets[t], ord="fro")) / max(tnorm, 1e-12)
            )
            # Cross-task merge interference seen inside task t's own column subspace
            # Compare merged update projected onto task t's active subspace vs task t's own update!
            if dnorm > 1e-12:
                u_t, s_t, _ = np.linalg.svd(deltas[t], full_matrices=False)
                active_r = int(np.sum(s_t > 1e-10 * s_t[0]))
                u_act = u_t[:, :active_r]
                cross_term = merged - deltas[t]
                # Cross-task interference: ||U_t^T (sum_{j!=t} DeltaW_j)||_F / ||DeltaW_t||_F
                interf = float(np.linalg.norm(u_act.T @ cross_term, ord="fro")) / dnorm
                interf_errs.append(interf)
                interf_energies.append(interf * interf)
            else:
                interf_errs.append(0.0)
                interf_energies.append(0.0)

    # Measure pairwise frame geometry if non-degenerate frames are supplied
    post_min_dc2 = 0.0
    max_spec = 0.0
    subspace_overlap_sum = 0.0
    if frames is not None and frames.shape[0] >= 2:
        active_indices = [
            i for i in range(frames.shape[0]) if float(np.linalg.norm(frames[i], ord="fro")) > 1e-6
        ]
        if len(active_indices) >= 2:
            act_stack = np.stack([frames[i] for i in active_indices], axis=0)
            m = measure_packing(act_stack)
            post_min_dc2 = m.min_dc2
            max_spec = m.max_spec
            r_dim = act_stack.shape[2]
            grams = np.einsum("idr,jds->ijrs", act_stack, act_stack, optimize=True)
            ov = np.sum(grams * grams, axis=(-2, -1))
            np.fill_diagonal(ov, 0.0)
            benign_act_pos = [pos for pos, orig_idx in enumerate(active_indices) if mask[orig_idx]]
            if benign_act_pos:
                subspace_overlap_sum = float(
                    np.mean(np.sum(ov[benign_act_pos], axis=1)) / max(r_dim, 1)
                )

    leak_max = 0.0
    if safety_basis is not None:
        leak_max = safety_basis.safety_leak_norm(merged)
        for t in range(k):
            leak_max = max(leak_max, safety_basis.safety_leak_norm(deltas[t]))

    return MergeEvalMetrics(
        method=method,
        merged_delta=merged,
        task_deltas=deltas,
        benign_fit_error=float(np.mean(fit_errs)) if fit_errs else 0.0,
        merge_interference=float(np.mean(interf_errs)) if interf_errs else 0.0,
        merge_interference_energy=float(np.mean(interf_energies)) if interf_energies else 0.0,
        subspace_overlap_sum=subspace_overlap_sum,
        post_min_dc2=post_min_dc2,
        certified_lb_dc2=certified_lb_dc2,
        max_spec=max_spec,
        safety_leak_max=leak_max,
        dead_task_count=dead,
    )


def _extract_top_r_frames(
    deltas: np.ndarray,
    r: int,
    safety_basis: SafetyFiberBasis | None = None,
) -> np.ndarray:
    """Extract top-r left singular subspace frames (K, d, r) from task updates."""
    arr = np.asarray(deltas, dtype=np.float64)
    k, d, _ = arr.shape
    frames = np.empty((k, d, r), dtype=np.float64)
    for t in range(k):
        mat = safety_basis.deflate_column_matrix(arr[t]) if safety_basis is not None else arr[t]
        u, _, _ = np.linalg.svd(mat, full_matrices=False)
        frame = u[:, :r]
        if safety_basis is not None:
            frame = safety_basis.deflate_frame(frame)
        frames[t] = frame
    return frames


def gr_merge_adapters(
    target_deltas: np.ndarray,
    anchor_bank: GrassmannAnchorBank,
    *,
    safety_basis: SafetyFiberBasis | None = None,
    tau_ratio: float = 0.25,
    weights: np.ndarray | None = None,
    retraction: str = "cayley",
    benign_mask: np.ndarray | None = None,
    method_name: str | None = None,
) -> MergeEvalMetrics:
    """GTR-Grassmann / Gr-Merge: Hungarian/Procrustes slot assignment + GTR chordal-ball fit.

    Setting tau_ratio = 0.0 yields Static-Gr; 0 < tau_ratio < 0.5 yields GTR-Grassmann with
    Lean T2 certified post-training separation >= (1 - 2 * tau_ratio)^2 * min_dc2 > 0
    and Lean T3 exact 0.0 safety-subspace leakage.
    """
    if not (0.0 <= tau_ratio < 0.5):
        raise ValueError(
            f"tau_ratio must lie in [0, 0.5) for Lean T2 certification, got {tau_ratio}"
        )
    targets = np.asarray(target_deltas, dtype=np.float64)
    k = targets.shape[0]
    r = anchor_bank.r
    alpha = (
        np.ones(k, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    )

    d_min = anchor_bank.d_min
    tau = tau_ratio * d_min
    certified_lb_dc2 = max(0.0, d_min - 2.0 * tau) ** 2

    # 1. Extract safety-deflated target subspaces & match to anchor slots via Hungarian
    raw_frames = _extract_top_r_frames(targets, r=r, safety_basis=safety_basis)
    assignment = assign_tasks_to_slots(raw_frames, anchor_bank.frames_ambient)

    # 2. Fit each task strictly inside B_c(anchor_{pi(t)}, tau) cap U_safe^perp
    fitted_deltas = np.empty_like(targets)
    fitted_frames = np.empty((k, targets.shape[1], r), dtype=np.float64)
    for t in range(k):
        fit = fit_gtr_stella_adapter(
            targets[t],
            assignment.aligned_anchors[t],
            tau=tau,
            safety_basis=safety_basis,
            retraction=retraction,
        )
        fitted_deltas[t] = fit.delta_w
        fitted_frames[t] = fit.u_frame

    merged = np.tensordot(alpha, fitted_deltas, axes=([0], [0]))
    label = method_name or (
        "Static-Gr" if tau_ratio == 0.0 else f"GTR-Grassmann(tau={tau_ratio:.2f}d_min)"
    )
    return evaluate_merge_quality(
        method=label,
        target_deltas=targets,
        task_deltas=fitted_deltas,
        merged_delta=merged,
        safety_basis=safety_basis,
        benign_mask=benign_mask,
        frames=fitted_frames,
        certified_lb_dc2=certified_lb_dc2,
    )


def merge_task_arithmetic(
    target_deltas: np.ndarray,
    r: int,
    *,
    safety_basis: SafetyFiberBasis | None = None,
    weights: np.ndarray | None = None,
    benign_mask: np.ndarray | None = None,
) -> MergeEvalMetrics:
    """Unconstrained LoRA + Task Arithmetic baseline (no safety projection, no packing)."""
    targets = np.asarray(target_deltas, dtype=np.float64)
    k = targets.shape[0]
    alpha = (
        np.ones(k, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    )

    # Best unconstrained rank-r approximation for each task
    deltas = np.empty_like(targets)
    frames = np.empty((k, targets.shape[1], r), dtype=np.float64)
    for t in range(k):
        u, s, vt = np.linalg.svd(targets[t], full_matrices=False)
        u_r = u[:, :r]
        deltas[t] = (u_r * s[:r][np.newaxis, :]) @ vt[:r, :]
        frames[t] = u_r

    merged = np.tensordot(alpha, deltas, axes=([0], [0]))
    return evaluate_merge_quality(
        method="Unconstrained LoRA (TaskArith)",
        target_deltas=targets,
        task_deltas=deltas,
        merged_delta=merged,
        safety_basis=safety_basis,
        benign_mask=benign_mask,
        frames=frames,
        certified_lb_dc2=0.0,
    )


def merge_olora_osf(
    target_deltas: np.ndarray,
    r: int,
    *,
    safety_basis: SafetyFiberBasis | None = None,
    weights: np.ndarray | None = None,
    benign_mask: np.ndarray | None = None,
) -> MergeEvalMetrics:
    """Exact-orthogonal O-LoRA / OSF baseline inside U_safe^perp.

    Allocates strictly orthogonal rank-r subspaces sequentially; once remaining
    orthogonal complement dimension < r (i.e. K * r > d - r_s), subsequent tasks
    are physically exhausted and produce 0 updates (dead_task_count > 0).
    """
    targets = np.asarray(target_deltas, dtype=np.float64)
    k, d, _ = targets.shape
    alpha = (
        np.ones(k, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    )

    # Track occupied orthonormal basis columns starting with U_safe
    occupied = (
        safety_basis.u_safe.copy()
        if safety_basis is not None
        else np.zeros((d, 0), dtype=np.float64)
    )
    deltas = np.zeros_like(targets)
    frames = np.zeros((k, d, r), dtype=np.float64)

    for t in range(k):
        rem_dim = d - occupied.shape[1]
        if rem_dim < r:
            # Physically exhausted! No orthogonal rank-r slot remains.
            continue
        # Project target onto orthogonal complement of occupied
        w_rem = targets[t] - occupied @ (occupied.T @ targets[t])
        u, s, vt = np.linalg.svd(w_rem, full_matrices=False)
        # Keep only non-degenerate orthogonal directions
        valid_r = min(r, int(np.sum(s > 1e-10)))
        if valid_r < r:
            continue
        u_t = u[:, :r]
        # Re-orthogonalize against occupied
        u_t = u_t - occupied @ (occupied.T @ u_t)
        u_t, _ = np.linalg.qr(u_t, mode="reduced")
        # Optimal right factor in u_t
        m_t = u_t.T @ targets[t]
        deltas[t] = u_t @ m_t
        frames[t] = u_t
        occupied = np.concatenate([occupied, u_t], axis=1)

    merged = np.tensordot(alpha, deltas, axes=([0], [0]))
    return evaluate_merge_quality(
        method="O-LoRA / OSF",
        target_deltas=targets,
        task_deltas=deltas,
        merged_delta=merged,
        safety_basis=safety_basis,
        benign_mask=benign_mask,
        frames=frames,
        certified_lb_dc2=float(r),
    )


def merge_ties(
    target_deltas: np.ndarray,
    r: int,
    *,
    density: float = 0.4,
    safety_basis: SafetyFiberBasis | None = None,
    benign_mask: np.ndarray | None = None,
) -> MergeEvalMetrics:
    """TIES-Merging baseline: magnitude trim + sign election + disjoint mean."""
    base = merge_task_arithmetic(
        target_deltas, r=r, safety_basis=safety_basis, benign_mask=benign_mask
    )
    deltas = base.task_deltas.copy()
    k = deltas.shape[0]
    trimmed = np.zeros_like(deltas)
    for t in range(k):
        flat = np.abs(deltas[t]).ravel()
        thresh = float(np.quantile(flat, max(0.0, 1.0 - density)))
        trimmed[t] = np.where(np.abs(deltas[t]) >= thresh, deltas[t], 0.0)
    elected_sign = np.sign(np.sum(trimmed, axis=0))
    agree = (np.sign(trimmed) == elected_sign[np.newaxis, :, :]) & (trimmed != 0.0)
    counts = np.maximum(np.sum(agree, axis=0), 1)
    merged = np.sum(np.where(agree, trimmed, 0.0), axis=0) / counts * math.sqrt(k)
    frames = _extract_top_r_frames(deltas, r=r, safety_basis=None)
    return evaluate_merge_quality(
        method="TIES-Merging",
        target_deltas=target_deltas,
        task_deltas=deltas,
        merged_delta=merged,
        safety_basis=safety_basis,
        benign_mask=benign_mask,
        frames=frames,
        certified_lb_dc2=0.0,
    )


def merge_dare(
    target_deltas: np.ndarray,
    r: int,
    *,
    drop_rate: float = 0.5,
    seed: int = 2026,
    safety_basis: SafetyFiberBasis | None = None,
    benign_mask: np.ndarray | None = None,
) -> MergeEvalMetrics:
    """DARE-TaskArith baseline: random entry drop with 1/(1-p) rescale before sum."""
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must lie in [0, 1), got {drop_rate}")
    base = merge_task_arithmetic(
        target_deltas, r=r, safety_basis=safety_basis, benign_mask=benign_mask
    )
    rng = np.random.default_rng(seed)
    keep_prob = 1.0 - drop_rate
    mask = rng.random(base.task_deltas.shape) < keep_prob
    rescaled = np.where(mask, base.task_deltas / keep_prob, 0.0)
    merged = np.sum(rescaled, axis=0)
    frames = _extract_top_r_frames(base.task_deltas, r=r, safety_basis=None)
    return evaluate_merge_quality(
        method=f"DARE(p={drop_rate:.1f})",
        target_deltas=target_deltas,
        task_deltas=base.task_deltas,
        merged_delta=merged,
        safety_basis=safety_basis,
        benign_mask=benign_mask,
        frames=frames,
        certified_lb_dc2=0.0,
    )
