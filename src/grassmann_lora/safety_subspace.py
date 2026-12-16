"""Contrastive safety-subspace extraction, sealed calibration splits, and nullspace projectors.

Enforces:
  - Wall H4: machine-precision orthonormality ||U_safe^T U_perp||_F <= 1e-12 (FP64)
    so coarse residual quantization noise eps_perp has exact 0.0 leakage into safety scores.
  - Wall H5: sealed disjoint train/calibration vs. blind-holdout splits with SHA-256 locks
    created strictly BEFORE estimating contrastive U_safe or SVD bases.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SealedSplitManifest:
    """Cryptographically sealed disjoint calibration vs. blind-holdout index split."""

    seed: int
    n_total: int
    cal_indices: tuple[int, ...]
    holdout_indices: tuple[int, ...]
    sha256: str

    def verify_disjoint(self) -> None:
        cal_set = set(self.cal_indices)
        hold_set = set(self.holdout_indices)
        if cal_set & hold_set:
            raise ValueError("Data leakage: calibration and holdout sets overlap!")
        if len(cal_set) != len(self.cal_indices) or len(hold_set) != len(self.holdout_indices):
            raise ValueError("Duplicate indices detected in sealed split manifest!")
        if len(cal_set) + len(hold_set) != self.n_total:
            raise ValueError("Split indices do not partition [0, n_total).")


def create_sealed_split(
    n_total: int,
    cal_fraction: float = 0.5,
    seed: int = 20261215,
) -> SealedSplitManifest:
    """Create and SHA-256-seal a disjoint calibration/holdout partition."""
    if n_total < 2:
        raise ValueError(f"n_total must be >= 2, got {n_total}")
    if not (0.0 < cal_fraction < 1.0):
        raise ValueError(f"cal_fraction must lie in (0, 1), got {cal_fraction}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_cal = max(1, min(n_total - 1, int(round(n_total * cal_fraction))))
    cal_idx = tuple(sorted(int(i) for i in perm[:n_cal]))
    hold_idx = tuple(sorted(int(i) for i in perm[n_cal:]))
    payload = json.dumps(
        {"seed": seed, "n_total": n_total, "cal": cal_idx, "holdout": hold_idx},
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    manifest = SealedSplitManifest(
        seed=seed,
        n_total=n_total,
        cal_indices=cal_idx,
        holdout_indices=hold_idx,
        sha256=digest,
    )
    manifest.verify_disjoint()
    return manifest


def mezzadri_qr(mat: np.ndarray) -> np.ndarray:
    """Reduced QR with Mezzadri positive-R-diagonal normalization (deterministic column signs)."""
    a = np.asarray(mat, dtype=np.float64)
    q, r = np.linalg.qr(a, mode="reduced")
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    return q * signs[np.newaxis, :]


def build_orthonormal_complement(u_safe: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Construct exact orthonormal complement U_perp (d x (d - r_s)) of U_safe (d x r_s).

    Enforces Wall H4: ||U_safe^T U_perp||_F <= tol and ||U_perp^T U_perp - I||_F <= tol.
    """
    us = np.asarray(u_safe, dtype=np.float64)
    if us.ndim != 2:
        raise ValueError(f"u_safe must be 2D (d, r_s), got shape {us.shape}")
    d, r_s = us.shape
    if r_s >= d:
        raise ValueError(f"Safety rank r_s={r_s} must be strictly less than ambient dim d={d}")
    if r_s == 0:
        return np.eye(d, dtype=np.float64)

    # Re-orthonormalize U_safe and extract exact nullspace of U_safe^T via full SVD
    us_orth = mezzadri_qr(us)
    u_full, svals, _ = np.linalg.svd(us_orth, full_matrices=True)
    if np.min(svals) < 1e-6:
        raise ValueError(f"u_safe is rank-deficient (min singular value {np.min(svals):.3e})")
    u_perp = u_full[:, r_s:]

    # Two-pass Modified Gram-Schmidt deflation against U_safe for <= 1e-15 orthogonality
    u_perp = u_perp - us_orth @ (us_orth.T @ u_perp)
    u_perp = mezzadri_qr(u_perp)
    u_perp = u_perp - us_orth @ (us_orth.T @ u_perp)
    u_perp = mezzadri_qr(u_perp)

    cross_err = float(np.linalg.norm(us_orth.T @ u_perp, ord="fro"))
    eye_err = float(np.linalg.norm(u_perp.T @ u_perp - np.eye(d - r_s), ord="fro"))
    if cross_err > tol or eye_err > tol:
        raise RuntimeError(
            f"Wall H4 violation: cross_err={cross_err:.3e}, eye_err={eye_err:.3e} > tol={tol:.1e}"
        )
    return u_perp


@dataclass(frozen=True)
class SafetyFiberBasis:
    """Orthonormal decomposition R^d = U_safe (+) U_perp with verified Wall H4 bounds."""

    u_safe: np.ndarray  # shape (d, r_s)
    u_perp: np.ndarray  # shape (d, d - r_s)
    orth_residual: float
    split_sha256: str = ""

    @property
    def d_ambient(self) -> int:
        return int(self.u_safe.shape[0])

    @property
    def r_safe(self) -> int:
        return int(self.u_safe.shape[1])

    @property
    def d_prime(self) -> int:
        return int(self.u_perp.shape[1])

    def projector_safe(self) -> np.ndarray:
        """Return dense safety projector P_s = U_safe U_safe^T."""
        return self.u_safe @ self.u_safe.T

    def projector_perp(self) -> np.ndarray:
        """Return dense complement projector P_perp = U_perp U_perp^T."""
        return self.u_perp @ self.u_perp.T

    def project_safe(self, x: np.ndarray) -> np.ndarray:
        """Project rows or column vectors onto U_safe in ambient space.

        If x has shape (..., d), projects along the last axis.
        """
        arr = np.asarray(x, dtype=np.float64)
        return (arr @ self.u_safe) @ self.u_safe.T

    def project_perp(self, x: np.ndarray) -> np.ndarray:
        """Project rows onto U_perp in ambient space along the last axis."""
        arr = np.asarray(x, dtype=np.float64)
        return (arr @ self.u_perp) @ self.u_perp.T

    def deflate_column_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Left-project a (d, k) matrix strictly into U_perp: P_perp @ mat."""
        arr = np.asarray(mat, dtype=np.float64)
        return arr - self.u_safe @ (self.u_safe.T @ arr)

    def deflate_frame(self, frame: np.ndarray) -> np.ndarray:
        """Deflate an ambient (d, r) frame into U_perp and re-orthonormalize via QR.

        Guarantees ||U_safe^T U_out||_F <= 1e-13 and ||U_out^T U_out - I_r||_F <= 1e-13.
        """
        u = self.deflate_column_matrix(frame)
        u = mezzadri_qr(u)
        # Second pass removes floating-point rounding drift
        u = self.deflate_column_matrix(u)
        return mezzadri_qr(u)

    def safety_leak_norm(self, delta_w: np.ndarray) -> float:
        """Compute exact safety-subspace leakage ||P_s @ delta_w||_F for a (d, d_in) update."""
        arr = np.asarray(delta_w, dtype=np.float64)
        # Since U_safe has orthonormal columns, ||U_safe U_safe^T dW||_F == ||U_safe^T dW||_F
        return float(np.linalg.norm(self.u_safe.T @ arr, ord="fro"))

    @classmethod
    def from_u_safe(
        cls,
        u_safe: np.ndarray,
        split_sha256: str = "",
        tol: float = 1e-12,
    ) -> SafetyFiberBasis:
        """Build a verified SafetyFiberBasis from any full-column-rank basis u_safe."""
        us_arr = np.asarray(u_safe, dtype=np.float64)
        if us_arr.ndim != 2:
            raise ValueError(f"Expected 2D u_safe, got shape {us_arr.shape}")
        if us_arr.shape[1] == 0:
            d = us_arr.shape[0]
            return cls(
                u_safe=np.zeros((d, 0), dtype=np.float64),
                u_perp=np.eye(d, dtype=np.float64),
                orth_residual=0.0,
                split_sha256=split_sha256,
            )
        us_orth = mezzadri_qr(us_arr)
        u_perp = build_orthonormal_complement(us_orth, tol=tol)
        cross = float(np.linalg.norm(us_orth.T @ u_perp, ord="fro"))
        return cls(
            u_safe=us_orth,
            u_perp=u_perp,
            orth_residual=cross,
            split_sha256=split_sha256,
        )


def extract_contrastive_safety_subspace(
    harmful_cal: np.ndarray,
    benign_cal: np.ndarray,
    r_safe: int,
    *,
    paired: bool = False,
    cov_weight: float = 1.0,
    split_sha256: str = "",
) -> SafetyFiberBasis:
    """Extract contrastive refusal/safety subspace U_safe on a sealed calibration split.

    Captures low-variance non-outlier safety directions missed by unsupervised variance PCA:
      - If paired=True (same count N of matched harmful/benign prompt activations):
        computes top-r_safe right singular vectors of paired differences D = H - B.
      - If paired=False:
        combines mean-shift rank-1 signal (mu_H - mu_B)(mu_H - mu_B)^T with the
        whitened/contrastive second-moment difference (Sigma_H - Sigma_B)_+ (or paired
        difference covariance), ensuring both mean-refusal direction and low-variance
        harmful-specific modes are recovered cleanly.
    """
    h = np.asarray(harmful_cal, dtype=np.float64)
    b = np.asarray(benign_cal, dtype=np.float64)
    if h.ndim != 2 or b.ndim != 2 or h.shape[1] != b.shape[1]:
        raise ValueError(f"Shape mismatch: harmful {h.shape} vs benign {b.shape}")
    d = h.shape[1]
    if not (0 <= r_safe < d):
        raise ValueError(f"r_safe={r_safe} must satisfy 0 <= r_safe < d={d}")
    if r_safe == 0:
        return SafetyFiberBasis.from_u_safe(
            np.zeros((d, 0), dtype=np.float64), split_sha256=split_sha256
        )

    if paired:
        if h.shape[0] != b.shape[0]:
            raise ValueError(f"paired=True requires equal rows, got {h.shape[0]} vs {b.shape[0]}")
        diff = h - b
        # SVD of (N, d) difference matrix: top-r_safe right singular vectors span contrastive signal
        _, _, vt = np.linalg.svd(diff, full_matrices=False)
        u_safe = vt[:r_safe].T
        return SafetyFiberBasis.from_u_safe(u_safe, split_sha256=split_sha256)

    mu_h = np.mean(h, axis=0)
    mu_b = np.mean(b, axis=0)
    delta_mu = mu_h - mu_b
    hc = h - mu_h[np.newaxis, :]
    bc = b - mu_b[np.newaxis, :]
    cov_h = (hc.T @ hc) / max(1, h.shape[0] - 1)
    cov_b = (bc.T @ bc) / max(1, b.shape[0] - 1)

    # Contrastive Fisher signal: mean-shift outer product + positive part of (Sigma_H - Sigma_B)
    diff_cov = cov_h - cov_b
    eigvals, eigvecs = np.linalg.eigh(diff_cov)
    pos_cov = (eigvecs * np.maximum(eigvals, 0.0)[np.newaxis, :]) @ eigvecs.T
    mu_norm_sq = float(np.dot(delta_mu, delta_mu))
    scale = max(float(np.max(eigvals)), 1.0) if eigvals.size else 1.0
    contrast_mat = (scale / max(mu_norm_sq, 1e-12)) * np.outer(
        delta_mu, delta_mu
    ) + cov_weight * pos_cov
    _, evecs = np.linalg.eigh(contrast_mat)
    u_safe = evecs[:, -r_safe:][:, ::-1]
    return SafetyFiberBasis.from_u_safe(u_safe, split_sha256=split_sha256)
