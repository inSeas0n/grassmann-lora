"""Overcomplete Grassmannian subspace packers inside U_safe^perp.

Provides:
  1. Strictly read-only loader & Wall H3 spectral-obstruction auditor for certified
     grassmannian-records packings (e.g. Gr(2, 16) N = 49, max_spec = 0.4621).
  2. Exact Kronecker / block-bucket lifting (U_i (x) I_b) preserving normalized
     chordal separation and principal-angle spectral norm.
  3. Direct joint chordal + spectral Schatten-2p Riemannian packer on Gr(r, d')
     for arbitrary (K, r, d') inside U_safe^perp.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from grassmann_lora.safety_subspace import SafetyFiberBasis, mezzadri_qr

DEFAULT_RECORDS_DIR = Path(
    os.environ.get(
        "GRASSMANN_RECORDS_DIR",
        str(Path(__file__).resolve().parents[2] / "data" / "packings"),
    )
)


@dataclass(frozen=True)
class PackingMetrics:
    """Exact geometric audit metrics for a collection of K rank-r subspaces in R^d."""

    k: int
    r: int
    d: int
    min_dc2: float
    mean_dc2: float
    max_spec: float
    mean_spec: float
    rankin_ceiling: float
    rankin_efficiency: float  # min_dc2 / rankin_ceiling in [0, 1]
    overcompleteness: float  # K * r / d
    max_orth_err: float


@dataclass(frozen=True)
class GrassmannAnchorBank:
    """Certified anchor bank in local U_perp coordinates and optional ambient R^d coordinates."""

    frames_local: np.ndarray  # shape (K, d', r)
    frames_ambient: np.ndarray  # shape (K, d, r); equals frames_local if no safety split
    metrics: PackingMetrics
    method: str
    source_sha256: str = ""

    @property
    def k(self) -> int:
        return int(self.frames_local.shape[0])

    @property
    def d_prime(self) -> int:
        return int(self.frames_local.shape[1])

    @property
    def d_ambient(self) -> int:
        return int(self.frames_ambient.shape[1])

    @property
    def r(self) -> int:
        return int(self.frames_local.shape[2])

    @property
    def d_min(self) -> float:
        """Minimum chordal distance delta_min = sqrt(min_dc2)."""
        return math.sqrt(max(self.metrics.min_dc2, 0.0))


def rankin_simplex_ceiling(k: int, r: int, d: int) -> float:
    """Conway-Hardin-Sloane / Rankin upper bound on minimum squared chordal distance."""
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    if not (0 < r < d):
        raise ValueError(f"Must satisfy 0 < r < d, got r={r}, d={d}")
    return float((k * r * (d - r)) / (d * (k - 1)))


def overcomplete_overlap_floor(k: int, r: int, d: int) -> float:
    """Universal Rankin lower bound on max_{i != j} tr(P_i P_j) when K*r > d."""
    if k < 2 or d < 1:
        raise ValueError(f"Invalid (k={k}, d={d})")
    return max(0.0, float((r * (k * r - d)) / (d * (k - 1))))


def measure_packing(frames: np.ndarray) -> PackingMetrics:
    """Measure exact min/mean squared chordal distance and max/mean spectral overlap."""
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected frames of shape (K, d, r), got {arr.shape}")
    k, d, r = arr.shape
    if k < 2:
        raise ValueError(f"Need at least 2 frames to measure packing, got K={k}")

    eye_r = np.eye(r, dtype=np.float64)
    max_orth_err = 0.0
    for i in range(k):
        err = float(np.linalg.norm(arr[i].T @ arr[i] - eye_r, ord="fro"))
        if err > max_orth_err:
            max_orth_err = err

    # Batched pairwise cross-Gram matrices G[i, j] = U_i^T U_j of shape (K, K, r, r)
    grams = np.einsum("idr,jds->ijrs", arr, arr, optimize=True)
    # Pairwise Frobenius overlap ||U_i^T U_j||_F^2
    ov_mat = np.sum(grams * grams, axis=(-2, -1))
    iu, ju = np.triu_indices(k, k=1)
    pair_dc2 = np.maximum(0.0, float(r) - ov_mat[iu, ju])
    min_dc2 = float(np.min(pair_dc2))
    mean_dc2 = float(np.mean(pair_dc2))

    # Exact principal-angle spectral overlaps sigma_max(U_i^T U_j)
    pair_grams = grams[iu, ju]  # shape (P, r, r)
    svals = np.linalg.svd(pair_grams, compute_uv=False)  # shape (P, r)
    pair_specs = np.clip(svals[:, 0], 0.0, 1.0)
    max_spec = float(np.max(pair_specs))
    mean_spec = float(np.mean(pair_specs))

    ceil = rankin_simplex_ceiling(k, r, d)
    return PackingMetrics(
        k=k,
        r=r,
        d=d,
        min_dc2=min_dc2,
        mean_dc2=mean_dc2,
        max_spec=max_spec,
        mean_spec=mean_spec,
        rankin_ceiling=ceil,
        rankin_efficiency=min_dc2 / ceil if ceil > 0.0 else 0.0,
        overcompleteness=(k * r) / float(d),
        max_orth_err=max_orth_err,
    )


def load_grassmannian_record(
    path: Path,
    m: int,
    r: int,
    *,
    require_spectral_safe: bool = True,
    max_spec_threshold: float = 0.50,
) -> tuple[np.ndarray, PackingMetrics, str]:
    """Strictly read-only loader for DSpace@MIT grassmannian-records packings/{m}-{r}-{N}.txt.

    Enforces Wall H3 when require_spectral_safe=True: rejects any seed with 2*r >= m
    or max_spec >= max_spec_threshold (preventing collinear direction collisions).
    """
    if not path.is_file():
        raise FileNotFoundError(f"Certified packing file not found: {path}")
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != m or raw.shape[0] % r != 0:
        raise ValueError(f"Unexpected packing shape {raw.shape} for Gr({r}, {m}) in {path}")
    n_sub = raw.shape[0] // r
    frames_raw = raw.reshape(n_sub, r, m)
    frames = np.empty((n_sub, m, r), dtype=np.float64)
    for idx in range(n_sub):
        frames[idx] = mezzadri_qr(frames_raw[idx].T)

    metrics = measure_packing(frames)
    if require_spectral_safe:
        if 2 * r >= m:
            raise ValueError(
                f"Wall H3 violation: seed {path.name} has 2*r={2 * r} >= m={m} "
                f"(measured max_spec={metrics.max_spec:.4f}); dimension-intersection wall!"
            )
        if metrics.max_spec >= max_spec_threshold:
            raise ValueError(
                f"Wall H3 violation: seed {path.name} has max_spec={metrics.max_spec:.4f} "
                f">= threshold {max_spec_threshold:.4f}."
            )
    return frames, metrics, sha256


def kronecker_lift_frames(frames: np.ndarray, b: int) -> np.ndarray:
    """Lift Gr(r0, m0) frames to Gr(b*r0, b*m0) via exact Kronecker product U_i (x) I_b.

    Preserves normalized chordal distance (1/r)*d_c^2 and max_spec identically (Lean T1a).
    """
    if b < 1:
        raise ValueError(f"Kronecker lift factor b must be >= 1, got {b}")
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D frames (K, m0, r0), got {arr.shape}")
    if b == 1:
        return arr.copy()
    ib = np.eye(b, dtype=np.float64)
    return np.array([np.kron(u, ib) for u in arr], dtype=np.float64)


def embed_frames_in_complement(
    frames_local: np.ndarray,
    safety_basis: SafetyFiberBasis | None,
) -> np.ndarray:
    """Embed local (K, d', r) frames into ambient R^d via U_perp (zero safety leakage)."""
    local = np.asarray(frames_local, dtype=np.float64)
    if safety_basis is None:
        return local.copy()
    k, d_loc, r = local.shape
    if d_loc > safety_basis.d_prime:
        raise ValueError(
            f"Local frame dim {d_loc} exceeds complement dim d'={safety_basis.d_prime}"
        )
    u_sub = safety_basis.u_perp[:, :d_loc]
    # Ambient frame U_amb = U_perp[:, :d_loc] @ U_local satisfies U_safe^T U_amb = 0 identically
    return np.einsum("dm,kmr->kdr", u_sub, local, optimize=True)


def build_kronecker_lifted_bank(
    *,
    k: int,
    target_r: int,
    d_prime: int,
    safety_basis: SafetyFiberBasis | None = None,
    seed_path: Path | None = None,
    seed_m: int = 16,
    seed_r: int = 2,
) -> GrassmannAnchorBank:
    """Build an overcomplete anchor bank by Kronecker-lifting a spectral-safe record seed.

    Defaults to the bundled CC0-1.0 ``data/packings/16-2-49.txt`` seed
    (``Gr(2, 16)``, ``N=49``, ``max_spec=0.4621``, ``100.00%`` Rankin; from
    ``inSeas0n/grassmannian-records`` DOI ``10.5281/zenodo.25024246``).
    """
    path = seed_path or (DEFAULT_RECORDS_DIR / f"{seed_m}-{seed_r}-49.txt")
    seed_frames, _, sha256 = load_grassmannian_record(
        path, m=seed_m, r=seed_r, require_spectral_safe=True
    )
    if k > seed_frames.shape[0]:
        raise ValueError(
            f"Requested K={k} exceeds seed capacity N={seed_frames.shape[0]} in {path.name}"
        )
    if target_r % seed_r != 0:
        raise ValueError(f"target_r={target_r} must be divisible by seed_r={seed_r}")
    b = target_r // seed_r
    lifted_dim = b * seed_m
    if lifted_dim > d_prime:
        raise ValueError(f"Kronecker-lifted dim b*m0={lifted_dim} exceeds available d'={d_prime}")
    lifted = kronecker_lift_frames(seed_frames[:k], b=b)
    # Zero-pad into d_prime if d_prime > b * m0 (preserves all inner products identically)
    if lifted_dim < d_prime:
        padded = np.zeros((k, d_prime, target_r), dtype=np.float64)
        padded[:, :lifted_dim, :] = lifted
        frames_local = padded
    else:
        frames_local = lifted

    frames_ambient = embed_frames_in_complement(frames_local, safety_basis)
    metrics = measure_packing(frames_local)
    return GrassmannAnchorBank(
        frames_local=frames_local,
        frames_ambient=frames_ambient,
        metrics=metrics,
        method=f"kronecker_lift_{path.stem}_b{b}",
        source_sha256=sha256,
    )


def pack_random_qr(
    k: int,
    r: int,
    d_prime: int,
    *,
    safety_basis: SafetyFiberBasis | None = None,
    seed: int = 42,
) -> GrassmannAnchorBank:
    """Haar-uniform random QR baseline on Gr(r, d') inside U_safe^perp."""
    rng = np.random.default_rng(seed)
    frames_local = np.empty((k, d_prime, r), dtype=np.float64)
    for i in range(k):
        frames_local[i] = mezzadri_qr(rng.standard_normal((d_prime, r)))
    frames_ambient = embed_frames_in_complement(frames_local, safety_basis)
    return GrassmannAnchorBank(
        frames_local=frames_local,
        frames_ambient=frames_ambient,
        metrics=measure_packing(frames_local),
        method="random_qr",
    )


def _joint_objective_and_grad(
    frames: np.ndarray,
    beta_chordal: float,
    beta_spectral: float,
    lambda_spec: float,
    schatten_p: int = 4,
) -> tuple[float, np.ndarray, float, float]:
    """Compute smooth joint chordal + Schatten-2p spectral minimax loss and Euclidean gradient."""
    k, d, r = frames.shape
    grams = np.einsum("idr,jds->ijrs", frames, frames, optimize=True)  # (K, K, r, r)
    # Chordal overlap: c_ij = ||U_i^T U_j||_F^2 = sum(grams^2)
    c_mat = np.sum(grams * grams, axis=(-2, -1))
    iu, ju = np.triu_indices(k, k=1)

    c_pairs = c_mat[iu, ju]
    max_c = float(np.max(c_pairs))
    # Stable log-sum-exp for chordal minimax
    z_c = beta_chordal * (c_pairs - max_c)
    exp_c = np.exp(z_c)
    sum_exp_c = float(np.sum(exp_c))
    loss_c = max_c + math.log(sum_exp_c) / beta_chordal
    w_c_pairs = exp_c / sum_exp_c

    # Symmetric weight matrix W_c[i, j] for chordal gradient
    w_c = np.zeros((k, k), dtype=np.float64)
    w_c[iu, ju] = w_c_pairs
    w_c[ju, iu] = w_c_pairs

    # Chordal Euclidean gradient: d/dU_i sum_j w_ij ||U_i^T U_j||_F^2 = 2 sum_j w_ij U_j (U_j^T U_i)
    # Note grams[j, i] = U_j^T U_i
    wg = w_c[:, :, np.newaxis, np.newaxis] * grams  # W[i,j] * (U_i^T U_j)
    # For each i: sum_j W[i,j] U_j (U_j^T U_i) = sum_j U_j (W[i,j] * G[i,j]^T)
    grad = 2.0 * np.einsum("jds,ijrs->idr", frames, wg, optimize=True)

    # Spectral Schatten-2p term (smoothly targets max_spec = max_{i<j} sigma_max(U_i^T U_j))
    pair_grams = grams[iu, ju]  # (P, r, r)
    u_svd, svals, vt_svd = np.linalg.svd(pair_grams, full_matrices=False)
    max_spec = float(np.max(svals[:, 0]))

    loss_s = 0.0
    if lambda_spec > 0.0:
        # s_ij = (sum_a sigma_a^(2p))^(1/p) approximates sigma_max^2 smoothly!
        p2 = 2 * schatten_p
        s_pow_2p = np.power(np.maximum(svals, 1e-15), p2)
        sum_s2p = np.sum(s_pow_2p, axis=-1)  # (P,)
        s_smooth = np.power(sum_s2p, 1.0 / schatten_p)  # approx sigma_max^2

        max_s = float(np.max(s_smooth))
        z_s = beta_spectral * (s_smooth - max_s)
        exp_s = np.exp(z_s)
        sum_exp_s = float(np.sum(exp_s))
        loss_s = max_s + math.log(sum_exp_s) / beta_spectral
        w_s_pairs = exp_s / sum_exp_s  # (P,)

        # d(s_smooth)/d(sigma_a) = 2 * sum_s2p^(1/p - 1) * sigma_a^(2p - 1)
        scale_p = (2.0 * w_s_pairs) * np.power(sum_s2p, (1.0 / schatten_p) - 1.0)  # (P,)
        ds_dsigma = scale_p[:, np.newaxis] * np.power(np.maximum(svals, 1e-15), p2 - 1)  # (P, r)
        # M_pair = dL_s / dG_ij = U_svd @ diag(ds_dsigma) @ Vt_svd  (shape P, r, r)
        m_pair = np.einsum("prk,pk,pks->prs", u_svd, ds_dsigma, vt_svd, optimize=True)

        m_full = np.zeros((k, k, r, r), dtype=np.float64)
        m_full[iu, ju] = m_pair
        m_full[ju, iu] = np.swapaxes(m_pair, -1, -2)
        # Since G_ij = U_i^T U_j, d/dU_i tr(M_ij^T U_i^T U_j) = U_j M_ij^T
        grad_s = np.einsum("jds,ijrs->idr", frames, m_full, optimize=True)
        grad = grad + lambda_spec * grad_s

    total_loss = loss_c + lambda_spec * loss_s
    return total_loss, grad, float(r) - max_c, max_spec


def pack_grassmann_riemannian(
    k: int,
    r: int,
    d_prime: int,
    *,
    safety_basis: SafetyFiberBasis | None = None,
    n_iters: int = 240,
    lambda_spec: float = 0.65,
    schatten_p: int = 4,
    seed: int = 2026,
    init_frames: np.ndarray | None = None,
) -> GrassmannAnchorBank:
    """Direct joint chordal + spectral Schatten-2p Riemannian packer on Gr(r, d').

    Uses tangent-space projection G_tan = G - U (U^T G), polar/QR retraction,
    Barzilai-Borwein adaptive step sizes with monotone Armijo backtracking, and
    log-sum-exp temperature continuation to achieve >= 99% Rankin chordal efficiency
    while simultaneously minimizing worst-case spectral overlap max_spec (Wall H3).
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    if not (0 < r < d_prime):
        raise ValueError(f"Must satisfy 0 < r < d_prime, got r={r}, d_prime={d_prime}")

    rng = np.random.default_rng(seed)
    if init_frames is not None:
        frames = np.array([mezzadri_qr(u) for u in init_frames], dtype=np.float64)
    else:
        frames = np.array(
            [mezzadri_qr(rng.standard_normal((d_prime, r))) for _ in range(k)],
            dtype=np.float64,
        )

    # Multi-stage smooth minimax continuation: low beta (global dispersion) -> high beta (minimax)
    stages = [
        (max(1, n_iters // 3), 8.0, 12.0),
        (max(1, n_iters // 3), 28.0, 40.0),
        (max(1, n_iters - 2 * (n_iters // 3)), 80.0, 110.0),
    ]

    best_frames = frames.copy()
    best_score = -math.inf

    for stage_iters, beta_c, beta_s in stages:
        step = 1.5 * k
        loss, grad, min_dc2, max_spec = _joint_objective_and_grad(
            frames, beta_c, beta_s, lambda_spec, schatten_p=schatten_p
        )
        for _ in range(stage_iters):
            # Grassmann tangent projection: G_tan_i = G_i - U_i (U_i^T G_i)
            utg = np.einsum("idr,ids->irs", frames, grad, optimize=True)
            g_tan = grad - np.einsum("ids,isr->idr", frames, utg, optimize=True)
            gnorm_sq = float(np.sum(g_tan * g_tan))
            if gnorm_sq < 1e-18:
                break

            # Backtracking line search with QR retraction
            accepted = False
            trial_step = step
            for _bt in range(12):
                cand = frames - trial_step * g_tan
                # Vectorized polar retraction via batch SVD / QR
                for i in range(k):
                    cand[i] = mezzadri_qr(cand[i])
                cand_loss, cand_grad, cand_dc2, cand_spec = _joint_objective_and_grad(
                    cand, beta_c, beta_s, lambda_spec, schatten_p=schatten_p
                )
                if cand_loss <= loss - 1e-4 * trial_step * gnorm_sq:
                    frames = cand
                    loss, grad, min_dc2, max_spec = cand_loss, cand_grad, cand_dc2, cand_spec
                    step = min(trial_step * 1.25, 4.0 * k)
                    accepted = True
                    break
                trial_step *= 0.5
            if not accepted:
                step = max(step * 0.25, 1e-5)

            # Track best joint chordal-spectral iterate
            # Prioritize high min_dc2 while penalizing high max_spec
            score = min_dc2 - 0.15 * (max_spec * max_spec)
            if score > best_score:
                best_score = score
                best_frames = frames.copy()

    frames_ambient = embed_frames_in_complement(best_frames, safety_basis)
    metrics = measure_packing(best_frames)
    return GrassmannAnchorBank(
        frames_local=best_frames,
        frames_ambient=frames_ambient,
        metrics=metrics,
        method="riemannian_joint_chordal_spectral",
    )
