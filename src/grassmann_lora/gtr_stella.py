"""Geodesic-Trust-Region Riemannian StelLA (GTR-Grassmann) Engine.

Implements:
  1. Exact Cayley (Wen-Yin O(d r^2) SMW) and Mezzadri Householder-QR Stiefel retractions.
  2. Optimal Procrustes + Hungarian task-to-anchor slot assignment minimizing chordal distance.
  3. Exact Grassmannian Geodesic-Trust-Region (GTR) chordal-ball projector enforcing
       P_s U_t = 0   AND   d_c(P_t, Pbar_{pi(t)}) <= tau < (1/2) * delta_min,
     so Lean Theorem T2 certifies post-training separation >= delta_min - 2 * tau > 0.
  4. Riemannian GTR-StelLA adapter solver unlocking correlated-cone plasticity over Static-Gr.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from grassmann_lora.safety_subspace import SafetyFiberBasis, mezzadri_qr


def chordal_distance_sq(u1: np.ndarray, u2: np.ndarray) -> float:
    """Exact squared chordal distance d_c^2(P1, P2) = r - ||U1^T U2||_F^2 for orthonormal frames."""
    a = np.asarray(u1, dtype=np.float64)
    b = np.asarray(u2, dtype=np.float64)
    r = a.shape[1]
    gram = a.T @ b
    ov = float(np.sum(gram * gram))
    return max(0.0, float(r) - ov)


def chordal_distance(u1: np.ndarray, u2: np.ndarray) -> float:
    """Exact chordal metric d_c(P1, P2) = sqrt(r - ||U1^T U2||_F^2) = ||P1 - P2||_F / sqrt(2)."""
    return math.sqrt(chordal_distance_sq(u1, u2))


def spectral_overlap(u1: np.ndarray, u2: np.ndarray) -> float:
    """Principal-angle spectral overlap ||U1^T U2||_2 = cos(theta_min) in [0, 1]."""
    svals = np.linalg.svd(
        np.asarray(u1, dtype=np.float64).T @ np.asarray(u2, dtype=np.float64), compute_uv=False
    )
    return float(np.clip(svals[0], 0.0, 1.0)) if svals.size else 0.0


def cayley_orthogonal_matrix(skew_a: np.ndarray) -> np.ndarray:
    """Exact rational/FP64 Cayley orthogonal matrix Q = (I - A)(I + A)^{-1} for A^T = -A."""
    a = np.asarray(skew_a, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected square skew matrix, got shape {a.shape}")
    skew_err = float(np.linalg.norm(a + a.T, ord="fro"))
    if skew_err > 1e-10:
        raise ValueError(f"Matrix is not skew-symmetric (||A + A^T||_F = {skew_err:.3e})")
    a = 0.5 * (a - a.T)
    eye = np.eye(a.shape[0], dtype=np.float64)
    # Solve (I + A)^T Q^T = (I - A)^T => Q = (I - A) (I + A)^{-1}
    return np.linalg.solve(eye + a.T, eye - a.T).T


def cayley_retract(u: np.ndarray, euc_grad: np.ndarray, step: float) -> np.ndarray:
    """Wen-Yin O(d r^2) Sherman-Morrison-Woodbury Cayley retraction on St(r, d).

    Moves along the skew-symmetric generator W = G_tan U^T - U G_tan^T where
    G_tan = (I - U U^T) G, preserving U_new^T U_new = I_r to machine precision.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    g_arr = np.asarray(euc_grad, dtype=np.float64)
    r = u_arr.shape[1]
    # Project gradient to Grassmann/Stiefel tangent space: P_U^perp G
    g_tan = g_arr - u_arr @ (u_arr.T @ g_arr)
    if float(np.linalg.norm(g_tan, ord="fro")) < 1e-18 or step == 0.0:
        return u_arr.copy()
    # W = G_tan U^T - U G_tan^T = A B^T with A = [G_tan, U], B = [U, -G_tan]
    # Note: U_new = (I + (step/2) W)^{-1} (I - (step/2) W) U  (descent along -G_tan)
    a_mat = np.concatenate([g_tan, u_arr], axis=1)  # (d, 2r)
    b_mat = np.concatenate([u_arr, -g_tan], axis=1)  # (d, 2r)
    bta = b_mat.T @ a_mat  # (2r, 2r)
    btu = b_mat.T @ u_arr  # (2r, r)
    lhs = np.eye(2 * r, dtype=np.float64) + (0.5 * step) * bta
    rhs = btu
    sol = np.linalg.solve(lhs, rhs)
    u_new = u_arr - step * (a_mat @ sol)
    return u_new


def qr_retract(u: np.ndarray, euc_grad: np.ndarray, step: float) -> np.ndarray:
    """Mezzadri sign-normalized QR retraction along Grassmann descent direction -G_tan."""
    u_arr = np.asarray(u, dtype=np.float64)
    g_arr = np.asarray(euc_grad, dtype=np.float64)
    g_tan = g_arr - u_arr @ (u_arr.T @ g_arr)
    return mezzadri_qr(u_arr - step * g_tan)


def procrustes_align(u_anchor: np.ndarray, u_target: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes rotation Q in O(r) minimizing ||U_anchor Q - U_target||_F."""
    w, _, vt = np.linalg.svd(u_anchor.T @ u_target, full_matrices=False)
    q = w @ vt
    return u_anchor @ q


@dataclass(frozen=True)
class SlotAssignment:
    """Optimal task-to-anchor assignment from Hungarian matching + Procrustes alignment."""

    slot_indices: tuple[int, ...]
    aligned_anchors: np.ndarray  # shape (K_tasks, d, r)
    chordal_costs_sq: tuple[float, ...]
    mean_cost_sq: float


def assign_tasks_to_slots(
    task_frames: np.ndarray,
    anchor_frames: np.ndarray,
) -> SlotAssignment:
    """Assign K task frames to N >= K anchor slots via exact Hungarian matching on d_c^2."""
    tasks = np.asarray(task_frames, dtype=np.float64)
    anchors = np.asarray(anchor_frames, dtype=np.float64)
    if tasks.ndim != 3 or anchors.ndim != 3:
        raise ValueError(f"Expected 3D arrays, got {tasks.shape} and {anchors.shape}")
    k_tasks, d_t, r_t = tasks.shape
    n_anchors, d_a, r_a = anchors.shape
    if d_t != d_a or r_t != r_a:
        raise ValueError(f"Dim mismatch: tasks {(d_t, r_t)} vs anchors {(d_a, r_a)}")
    if k_tasks > n_anchors:
        raise ValueError(f"Not enough anchor slots ({n_anchors}) for {k_tasks} tasks.")

    # Cost matrix C[t, s] = d_c^2(task_t, anchor_s) = r - ||T_t^T A_s||_F^2
    grams = np.einsum("tdp,sdq->tspq", tasks, anchors, optimize=True)
    cost = np.maximum(0.0, float(r_t) - np.sum(grams * grams, axis=(-2, -1)))
    row_ind, col_ind = linear_sum_assignment(cost)

    slot_list = [0] * k_tasks
    aligned = np.empty_like(tasks)
    costs = [0.0] * k_tasks
    for t_idx, s_idx in zip(row_ind, col_ind, strict=True):
        t_i = int(t_idx)
        s_i = int(s_idx)
        slot_list[t_i] = s_i
        aligned[t_i] = procrustes_align(anchors[s_i], tasks[t_i])
        costs[t_i] = float(cost[t_i, s_i])

    return SlotAssignment(
        slot_indices=tuple(slot_list),
        aligned_anchors=aligned,
        chordal_costs_sq=tuple(costs),
        mean_cost_sq=float(np.mean(costs)) if costs else 0.0,
    )


def project_to_gtr_ball(
    u_cand: np.ndarray,
    u_anchor: np.ndarray,
    tau: float,
    *,
    safety_basis: SafetyFiberBasis | None = None,
) -> np.ndarray:
    """Exact Riemannian geodesic projection onto the chordal trust-region ball B_c(U_anchor, tau).

    Enforces BOTH:
      1. Exact safety-nullspace containment: P_s U_out = 0 (<= 1e-13) if safety_basis is given.
      2. Exact chordal trust-region constraint: d_c(P_out, P_anchor) <= tau (<= 1e-12 slack).

    Follows the minimal Grassmannian geodesic U(t) = U0 cos(t Theta) + H sin(t Theta) and
    solves sum_k sin^2(t * theta_k) = tau^2 via exact safeguarded bisection.
    """
    if tau < 0.0:
        raise ValueError(f"Trust-region radius tau must be >= 0, got {tau}")

    anchor = (
        safety_basis.deflate_frame(u_anchor) if safety_basis is not None else mezzadri_qr(u_anchor)
    )
    if tau == 0.0:
        return anchor

    cand = safety_basis.deflate_frame(u_cand) if safety_basis is not None else mezzadri_qr(u_cand)

    # Principal angles via SVD of anchor^T @ cand = W diag(cos theta) V^T
    w, cos_theta, vt = np.linalg.svd(anchor.T @ cand, full_matrices=False)
    cos_theta = np.clip(cos_theta, 0.0, 1.0)
    theta = np.arccos(cos_theta)  # principal angles in [0, pi/2]
    sin_theta = np.sin(theta)
    dc = math.sqrt(float(np.sum(sin_theta * sin_theta)))

    if dc <= tau:
        # Already strictly inside trust region; align frame basis smoothly
        return cand

    # Build orthonormal geodesic tangent directions H_k strictly orthogonal to anchor (and U_safe)
    u0 = anchor @ w  # (d, r)
    cand_rot = cand @ vt.T  # (d, r)
    z = cand_rot - u0 * cos_theta[np.newaxis, :]
    if safety_basis is not None:
        z = safety_basis.deflate_column_matrix(z)
    # Remove any residual projection onto u0
    z = z - u0 @ (u0.T @ z)

    h_dirs = np.zeros_like(z)
    active = sin_theta > 1e-11
    if np.any(active):
        z_act = z[:, active]
        # Re-orthonormalize active tangent directions against each other and u0
        q_act = mezzadri_qr(z_act)
        q_act = q_act - u0 @ (u0.T @ q_act)
        if safety_basis is not None:
            q_act = safety_basis.deflate_column_matrix(q_act)
        q_act = mezzadri_qr(q_act)
        # Preserve column signs matching z_act
        dots = np.sum(q_act * z_act, axis=0)
        q_act = q_act * np.where(dots >= 0.0, 1.0, -1.0)[np.newaxis, :]
        h_dirs[:, active] = q_act

    # Solve f(t) = sum_k sin^2(t * theta_k) = tau^2 on t in [0, 1] (strictly increasing)
    # Pull back target slightly by 1e-12 relative margin so numerical QR stays <= tau
    tau_sq_target = (tau * (1.0 - 1e-12)) ** 2
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(np.sin(mid * theta) ** 2))
        if val < tau_sq_target:
            lo = mid
        else:
            hi = mid
    t_star = lo

    u_geo = (
        u0 * np.cos(t_star * theta)[np.newaxis, :] + h_dirs * np.sin(t_star * theta)[np.newaxis, :]
    )
    u_out = u_geo @ vt
    return safety_basis.deflate_frame(u_out) if safety_basis is not None else mezzadri_qr(u_out)


@dataclass(frozen=True)
class GTRAdapterFit:
    """Result of fitting a GTR-StelLA adapter DeltaW = U S V^T inside a trust region."""

    u_frame: np.ndarray  # (d_out, r), orthonormal, P_s U = 0
    s_core: np.ndarray  # (r, r), diagonal singular values
    vt_right: np.ndarray  # (r, d_in), orthonormal rows
    delta_w: np.ndarray  # (d_out, d_in) = U @ S @ V^T
    anchor_dist_dc: float  # measured d_c(P_t, Pbar_t) <= tau
    fit_rel_error: float  # ||DeltaW - W_target||_F / ||W_target||_F
    safety_leak: float  # ||P_s DeltaW||_F (<= 1e-12)


def fit_gtr_stella_adapter(
    target_delta: np.ndarray,
    u_anchor: np.ndarray,
    tau: float,
    *,
    safety_basis: SafetyFiberBasis | None = None,
    retraction: str = "cayley",
    n_steps: int = 25,
) -> GTRAdapterFit:
    """Fit DeltaW = U S V^T to target_delta under P_s U = 0 and d_c(P, Pbar) <= tau.

    Since for any fixed orthonormal U, the optimal right factor minimizing ||U M - W||_F
    is M* = U^T W (with optimal residual ||(I - U U^T) W||_F^2), the optimal subspace
    maximizes ||U^T (P_perp W)||_F^2 inside the chordal ball B_c(U_anchor, tau).
    For exact low-rank or general targets, we take the top-r singular subspace of P_perp W,
    project onto the GTR chordal ball, and optionally polish via Riemannian Cayley/QR ascent.
    """
    w_tgt = np.asarray(target_delta, dtype=np.float64)
    anchor = (
        safety_basis.deflate_frame(u_anchor) if safety_basis is not None else mezzadri_qr(u_anchor)
    )
    r = anchor.shape[1]

    w_safe_proj = safety_basis.deflate_column_matrix(w_tgt) if safety_basis is not None else w_tgt
    tgt_norm = float(np.linalg.norm(w_tgt, ord="fro"))

    if tau == 0.0:
        u_opt = anchor
    else:
        # Unconstrained optimal subspace in U_safe^perp: top-r left singular vectors of w_safe_proj
        u_svd, _, _ = np.linalg.svd(w_safe_proj, full_matrices=False)
        u_unconstrained = u_svd[:, :r]
        u_opt = project_to_gtr_ball(u_unconstrained, anchor, tau, safety_basis=safety_basis)

        # Polish on the GTR ball boundary via Riemannian gradient ascent on f(U) = 0.5 ||U^T W||_F^2
        # (improves non-isotropic spectrum trade-offs when target rank > r or singular values vary!)
        best_obj = float(np.sum((u_opt.T @ w_safe_proj) ** 2))
        wwt = w_safe_proj @ w_safe_proj.T
        spec_scale = max(float(np.linalg.norm(wwt, ord=2)), 1e-12)
        step = 0.5 / spec_scale
        u_cur = u_opt.copy()
        retract_fn = cayley_retract if retraction == "cayley" else qr_retract
        for _ in range(n_steps):
            # Descent direction on -0.5 ||U^T W||_F^2 is euc_grad = -W W^T U
            euc_grad = -(wwt @ u_cur)
            if safety_basis is not None:
                euc_grad = safety_basis.deflate_column_matrix(euc_grad)
            u_try = retract_fn(u_cur, euc_grad, step)
            u_try = project_to_gtr_ball(u_try, anchor, tau, safety_basis=safety_basis)
            obj_try = float(np.sum((u_try.T @ w_safe_proj) ** 2))
            if obj_try > best_obj + 1e-14:
                best_obj = obj_try
                u_cur = u_try
                u_opt = u_try
                step *= 1.15
            else:
                step *= 0.5
                if step < 1e-10 / spec_scale:
                    break

    # Exact optimal right factor M = U^T W_perp = S_core V^T
    m_opt = u_opt.T @ w_safe_proj  # (r, d_in)
    u_m, s_vals, vt_right = np.linalg.svd(m_opt, full_matrices=False)
    u_final = u_opt @ u_m  # rotates U within the exact same subspace P = U U^T!
    if safety_basis is not None:
        u_final = safety_basis.deflate_frame(u_final)
    s_core = np.diag(s_vals)
    delta_w = (u_final * s_vals[np.newaxis, :]) @ vt_right

    fit_err = float(np.linalg.norm(delta_w - w_tgt, ord="fro")) / max(tgt_norm, 1e-12)
    leak = safety_basis.safety_leak_norm(delta_w) if safety_basis is not None else 0.0
    dc = chordal_distance(u_final, anchor)
    return GTRAdapterFit(
        u_frame=u_final,
        s_core=s_core,
        vt_right=vt_right,
        delta_w=delta_w,
        anchor_dist_dc=dc,
        fit_rel_error=fit_err,
        safety_leak=leak,
    )
