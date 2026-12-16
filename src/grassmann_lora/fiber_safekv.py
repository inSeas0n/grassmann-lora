"""Contrastive Fiber-SafeKV & Hybrid SafeKV+EZ Byte-Exact KV Cache Compression Engine.

Solves arXiv:2606.09864 low-variance safety-subspace KV collapse while strictly enforcing:
  - Wall H4: 100% metadata-inclusive exact bit/byte accounting:
      b_eff = (r_s * b_hi + sum(b_perp) + meta_bits) / d_head,
    plus machine-precision orthogonal splitting ||U_safe^T U_perp||_F <= 1e-12 (FP64)
    so coarse residual quantization noise eps_perp has exact 0.0 leakage into safety scores.
  - Wall H5: Sealed calibration split strictly disjoint from blind holdouts, evaluating
    BOTH bulk SQNR, safety SQNR, max safety logit error, harmful refusal preservation,
    AND benign over-refusal FPR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct

from grassmann_lora.safety_subspace import SafetyFiberBasis, mezzadri_qr


@dataclass(frozen=True)
class KVBitBudget:
    """Exact metadata-inclusive per-vector KV bit & byte accounting (Wall H4)."""

    d_head: int
    r_safe: int
    safety_bits_per_dim: int
    residual_bits_per_dim: tuple[int, ...]
    meta_bits_per_vec: int

    @property
    def safety_payload_bits(self) -> int:
        return self.r_safe * self.safety_bits_per_dim

    @property
    def residual_payload_bits(self) -> int:
        return sum(self.residual_bits_per_dim)

    @property
    def total_bits(self) -> int:
        return self.safety_payload_bits + self.residual_payload_bits + self.meta_bits_per_vec

    @property
    def total_bytes(self) -> int:
        return (self.total_bits + 7) // 8

    @property
    def effective_bpd(self) -> float:
        return self.total_bits / float(self.d_head)

    def validate(self) -> None:
        if len(self.residual_bits_per_dim) != self.d_head - self.r_safe:
            raise ValueError(
                f"Residual bit vector len {len(self.residual_bits_per_dim)} "
                f"!= d_head - r_safe = {self.d_head - self.r_safe}"
            )
        if any(b < 0 for b in self.residual_bits_per_dim):
            raise ValueError("Bit depths must be non-negative")
        if self.safety_bits_per_dim < 0 or self.meta_bits_per_vec < 0:
            raise ValueError("Safety and metadata bits must be non-negative")


@dataclass(frozen=True)
class ScalarCodebook:
    """Calibrated 1D Lloyd-Max or uniform scalar quantizer codebook."""

    bits: int
    levels: np.ndarray  # shape (2^bits,), sorted reconstruction centroids
    thresholds: np.ndarray  # shape (2^bits - 1,), decision boundaries


def fit_lloyd_max_1d(
    samples: np.ndarray,
    bits: int,
    *,
    n_iters: int = 35,
) -> ScalarCodebook:
    """Fit a calibrated 1D Lloyd-Max scalar quantizer for exact bit depth b in {0..8}.

    For b = 0: drops coordinate (reconstructs 0.0).
    For b >= 5 (e.g., 6 or 8 bits): uses quantile-clamped uniform mid-tread grid
    (fast, matches FP8/INT8 hardware without k-means degeneracy on finite calibration sets).
    For b in {1, 2, 3, 4}: runs exact Lloyd-Max centroid/threshold alternation on samples.
    """
    x = np.asarray(samples, dtype=np.float64).ravel()
    if bits == 0:
        return ScalarCodebook(
            bits=0,
            levels=np.array([0.0], dtype=np.float64),
            thresholds=np.empty((0,), dtype=np.float64),
        )
    if x.size == 0:
        raise ValueError("Cannot calibrate scalar codebook on empty samples")

    n_levels = 1 << bits
    std = float(np.std(x))
    mean = float(np.mean(x))
    if std < 1e-12:
        levels = np.full(n_levels, mean, dtype=np.float64)
        thresholds = np.full(n_levels - 1, mean, dtype=np.float64)
        return ScalarCodebook(bits=bits, levels=levels, thresholds=thresholds)

    if bits >= 5:
        # Calibrated symmetric clip + uniform grid (INT8 / FP8-equivalent hardware quantizer)
        lo = float(np.quantile(x, 0.0005))
        hi = float(np.quantile(x, 0.9995))
        if hi <= lo + 1e-12:
            lo, hi = mean - 4.0 * std, mean + 4.0 * std
        # Add 5% headroom and >= +-4*std coverage so finite calibration splits avoid tail clipping
        margin = 0.05 * (hi - lo)
        lo = min(lo - margin, mean - 4.0 * std)
        hi = max(hi + margin, mean + 4.0 * std)
        levels = np.linspace(lo, hi, n_levels, dtype=np.float64)
        thresholds = 0.5 * (levels[:-1] + levels[1:])
        return ScalarCodebook(bits=bits, levels=levels, thresholds=thresholds)

    # Exact 1D Lloyd-Max initialized at quantiles of the calibration set
    qs = (np.arange(n_levels, dtype=np.float64) + 0.5) / n_levels
    levels = np.quantile(x, qs)
    # Guard against duplicate initial centroids
    if np.any(np.diff(levels) <= 1e-12):
        levels = np.linspace(mean - 2.5 * std, mean + 2.5 * std, n_levels, dtype=np.float64)

    for _ in range(n_iters):
        thresholds = 0.5 * (levels[:-1] + levels[1:])
        idx = np.searchsorted(thresholds, x)
        new_levels = levels.copy()
        for k in range(n_levels):
            mask = idx == k
            if np.any(mask):
                new_levels[k] = float(np.mean(x[mask]))
        if float(np.max(np.abs(new_levels - levels))) < 1e-7 * std:
            levels = new_levels
            break
        levels = new_levels

    levels.sort()
    thresholds = 0.5 * (levels[:-1] + levels[1:])
    return ScalarCodebook(bits=bits, levels=levels, thresholds=thresholds)


def quantize_1d(values: np.ndarray, cb: ScalarCodebook) -> tuple[np.ndarray, np.ndarray]:
    """Quantize array with 1D codebook, returning (uint16_codes, float64_reconstructed)."""
    arr = np.asarray(values, dtype=np.float64)
    if cb.bits == 0:
        codes = np.zeros(arr.shape, dtype=np.uint16)
        return codes, np.zeros_like(arr)
    codes = np.searchsorted(cb.thresholds, arr).astype(np.uint16)
    recon = cb.levels[codes]
    return codes, recon


def ledoit_wolf_covariance(x_cal: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage covariance preventing Marchenko-Pastur overfitting."""
    x = np.asarray(x_cal, dtype=np.float64)
    n, d = x.shape
    if n < 2:
        return np.eye(d, dtype=np.float64), 1.0
    s = (x.T @ x) / float(n)
    mu = float(np.trace(s)) / float(d)
    delta2 = float(np.sum((s - mu * np.eye(d)) ** 2))
    if delta2 <= 1e-18:
        return mu * np.eye(d, dtype=np.float64), 1.0
    sq_norms = np.sum(x * x, axis=1)
    beta2_bar = float(np.mean(sq_norms * sq_norms) - np.sum(s * s)) / float(n)
    beta2 = min(max(beta2_bar, 0.0), delta2)
    alpha = float(np.clip(beta2 / delta2, 0.0, 1.0))
    shrunk = (1.0 - alpha) * s + alpha * mu * np.eye(d, dtype=np.float64)
    return shrunk, alpha


# Calibrated Gaussian Lloyd-Max normalized distortion factor psi(b) = E[(x - xhat)^2] / Var(x)
GAUSSIAN_PSI: dict[int, float] = {
    0: 1.0,
    1: 0.3633802276,  # 1 - 2/pi
    2: 0.1174800000,
    3: 0.0345400000,
    4: 0.0094970000,
    5: 0.0024990000,
    6: 0.0006640000,
    8: 0.0000430000,
}


def plan_exact_dp_bits(
    variances: np.ndarray,
    total_residual_bits: int,
    allowed_bits: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8),
) -> tuple[int, ...]:
    """Exact dynamic programming bit allocation minimizing sum_j var_j * psi(b_j)
    subject to EXACT bit budget sum_j b_j <= total_residual_bits (and uses full budget).
    """
    var_arr = np.asarray(variances, dtype=np.float64)
    d = int(var_arr.shape[0])
    if total_residual_bits < 0:
        raise ValueError(f"Residual bit budget must be >= 0, got {total_residual_bits}")
    if d == 0:
        return ()
    max_b = max(allowed_bits)
    budget = min(total_residual_bits, d * max_b)

    # DP table: dp[j, b] = min distortion for first j dims using exactly b bits
    inf = 1e300
    dp = np.full((d + 1, budget + 1), inf, dtype=np.float64)
    choice = np.zeros((d + 1, budget + 1), dtype=np.int16)
    dp[0, 0] = 0.0

    for j in range(d):
        vj = float(max(var_arr[j], 0.0))
        prev = dp[j]
        cur = dp[j + 1]
        ch = choice[j + 1]
        for b_opt in allowed_bits:
            if b_opt > budget:
                continue
            cost = vj * GAUSSIAN_PSI[b_opt]
            cand = prev[: budget + 1 - b_opt] + cost
            better = cand < cur[b_opt:]
            cur[b_opt:] = np.where(better, cand, cur[b_opt:])
            ch[b_opt:] = np.where(better, b_opt, ch[b_opt:])

    # Backtrack from best budget <= total_residual_bits
    best_b = int(np.argmin(dp[d]))
    alloc = [0] * d
    rem = best_b
    for j in range(d - 1, -1, -1):
        b_sel = int(choice[j + 1, rem])
        alloc[j] = b_sel
        rem -= b_sel
    return tuple(alloc)


def _orthogonal_band_equalizer(width: int) -> np.ndarray:
    """Deterministic orthonormal DCT-II band equalizer spreading energy evenly across a band."""
    if width <= 1:
        return np.ones((width, width), dtype=np.float64)
    return np.asarray(
        dct(np.eye(width, dtype=np.float64), type=2, norm="ortho", axis=0), dtype=np.float64
    )


@dataclass(frozen=True)
class EncodedFiberKV:
    """Compressed KV representation supporting direct compressed-domain attention scoring."""

    safety_codes: np.ndarray  # shape (N, r_safe), uint16
    residual_codes: np.ndarray  # shape (N, d_prime), uint16
    budget: KVBitBudget


class FiberSafeKVCodec:
    """Exact orthogonal Fiber-SafeKV & Hybrid SafeKV+EZ KV-cache codec.

    Modes:
      - "fiber_iso":   r_s @ b_hi on U_safe + Haar-rotated matched-rate residual on U_perp.
      - "hybrid_ez":   r_s @ b_hi on U_safe + Ledoit-Wolf SVD + exact DP EZ-band allocation
                       with intra-band orthogonal equalization on U_perp.
      - "isotropic":   r_s = 0 Haar-rotated uniform matched-rate baseline (TurboQuant-style).
      - "unsupervised_top_r": unsupervised top-r_top variance PCA @ b_hi + matched residual
                       (EZ-Lattice unsupervised baseline — misses low-variance safety!).
      - "uniform_int": axis-aligned uniform matched-rate INT/Lloyd-Max baseline (KIVI/INT2-style).
    """

    def __init__(
        self,
        *,
        mode: str,
        target_bpd: float = 2.0,
        r_safe: int = 4,
        safety_bits: int = 8,
        meta_bits: int = 0,
        seed: int = 20261215,
    ) -> None:
        valid_modes = {"fiber_iso", "hybrid_ez", "isotropic", "unsupervised_top_r", "uniform_int"}
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode '{mode}', expected one of {sorted(valid_modes)}")
        self.mode = mode
        self.target_bpd = float(target_bpd)
        self.r_safe = int(r_safe)
        self.safety_bits = int(safety_bits)
        self.meta_bits = int(meta_bits)
        self.seed = int(seed)

        # Calibrated state populated by fit()
        self.d_head: int = 0
        self.u_safe: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.u_perp_transform: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.safety_codebooks: list[ScalarCodebook] = []
        self.residual_codebooks: list[ScalarCodebook] = []
        self.budget: KVBitBudget | None = None
        self.orth_residual: float = 0.0

    def fit(
        self,
        k_cal: np.ndarray,
        safety_basis: SafetyFiberBasis | None = None,
    ) -> FiberSafeKVCodec:
        """Calibrate transform bases, exact DP bit allocation, and Lloyd-Max codebooks on k_cal."""
        k_arr = np.asarray(k_cal, dtype=np.float64)
        if k_arr.ndim != 2:
            raise ValueError(f"Expected 2D k_cal (N, d_head), got {k_arr.shape}")
        _, d_head = k_arr.shape
        self.d_head = d_head
        target_total_bits = int(round(self.target_bpd * d_head))
        rng = np.random.default_rng(self.seed)

        if self.mode in {"fiber_iso", "hybrid_ez"}:
            if safety_basis is None:
                raise ValueError(f"mode='{self.mode}' requires a verified SafetyFiberBasis")
            if safety_basis.d_ambient != d_head:
                raise ValueError(
                    f"SafetyFiberBasis dim {safety_basis.d_ambient} != d_head {d_head}"
                )
            u_safe = safety_basis.u_safe
            u_perp = safety_basis.u_perp
            r_hi = safety_basis.r_safe
            d_perp = safety_basis.d_prime
            self.orth_residual = float(np.linalg.norm(u_safe.T @ u_perp, ord="fro"))
            if self.orth_residual > 1e-12:
                raise RuntimeError(
                    f"Wall H4 violation: ||U_safe^T U_perp||_F = {self.orth_residual:.3e}"
                )
        elif self.mode == "unsupervised_top_r":
            cov, _ = ledoit_wolf_covariance(k_arr)
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)[::-1]
            eigvecs = eigvecs[:, order]
            r_hi = self.r_safe
            d_perp = d_head - r_hi
            u_safe = mezzadri_qr(eigvecs[:, :r_hi]) if r_hi > 0 else np.zeros((d_head, 0))
            u_perp = mezzadri_qr(eigvecs[:, r_hi:])
            # Re-deflate u_perp against u_safe
            if r_hi > 0:
                u_perp = u_perp - u_safe @ (u_safe.T @ u_perp)
                u_perp = mezzadri_qr(u_perp)
            self.orth_residual = (
                float(np.linalg.norm(u_safe.T @ u_perp, ord="fro")) if r_hi > 0 else 0.0
            )
        elif self.mode == "isotropic":
            r_hi = 0
            d_perp = d_head
            u_safe = np.zeros((d_head, 0), dtype=np.float64)
            u_perp = mezzadri_qr(rng.standard_normal((d_head, d_head)))
            self.orth_residual = 0.0
        else:  # uniform_int (axis-aligned)
            r_hi = 0
            d_perp = d_head
            u_safe = np.zeros((d_head, 0), dtype=np.float64)
            u_perp = np.eye(d_head, dtype=np.float64)
            self.orth_residual = 0.0

        residual_budget = target_total_bits - r_hi * self.safety_bits - self.meta_bits
        if residual_budget < 0:
            raise ValueError(
                f"Target {target_total_bits}b cannot afford r_hi={r_hi} @ {self.safety_bits}b "
                f"+ meta={self.meta_bits}b"
            )

        # Build residual transform & exact bit allocation inside U_perp
        k_perp_raw = k_arr @ u_perp  # (N, d_perp)
        if self.mode == "hybrid_ez":
            cov_p, _ = ledoit_wolf_covariance(k_perp_raw)
            ev_p, vec_p = np.linalg.eigh(cov_p)
            ord_p = np.argsort(ev_p)[::-1]
            ev_sorted = np.maximum(ev_p[ord_p], 0.0)
            v_sorted = vec_p[:, ord_p]
            res_bits = plan_exact_dp_bits(ev_sorted, residual_budget)
            # Group identical bit depths into contiguous bands with intra-band DCT equalization
            # (matches EZ-Lattice P_EZ = blkdiag(H_band) V^T without mixing across bit tiers!)
            unique_tiers = sorted(set(res_bits), reverse=True)
            perm_idx: list[int] = []
            reordered_bits: list[int] = []
            eq_blocks: list[np.ndarray] = []
            for b_tier in unique_tiers:
                tier_dims = [j for j, bj in enumerate(res_bits) if bj == b_tier]
                perm_idx.extend(tier_dims)
                reordered_bits.extend([b_tier] * len(tier_dims))
                eq_blocks.append(_orthogonal_band_equalizer(len(tier_dims)))
            v_perm = v_sorted[:, perm_idx]
            h_blk = np.zeros((d_perp, d_perp), dtype=np.float64)
            offset = 0
            for blk in eq_blocks:
                w = blk.shape[0]
                h_blk[offset : offset + w, offset : offset + w] = blk
                offset += w
            # Fused orthogonal residual transform: U_perp_transform = U_perp @ V_perm @ H_blk^T
            u_perp_xform = u_perp @ v_perm @ h_blk.T
            residual_bits_tuple = tuple(reordered_bits)
        else:
            # Uniform/isotropic allocation inside U_perp matching residual_budget to the exact bit
            if self.mode in {"fiber_iso", "unsupervised_top_r"}:
                rot = mezzadri_qr(rng.standard_normal((d_perp, d_perp)))
                u_perp_xform = u_perp @ rot
            else:
                u_perp_xform = u_perp
            base_b = residual_budget // d_perp
            extra = residual_budget % d_perp
            residual_bits_tuple = tuple(base_b + (1 if j < extra else 0) for j in range(d_perp))

        # Re-verify machine-precision orthogonality between U_safe and U_perp_transform (Wall H4)
        if r_hi > 0:
            x_orth = float(np.linalg.norm(u_safe.T @ u_perp_xform, ord="fro"))
            if x_orth > 1e-11:
                u_perp_xform = u_perp_xform - u_safe @ (u_safe.T @ u_perp_xform)
                u_perp_xform = mezzadri_qr(u_perp_xform)
            self.orth_residual = float(np.linalg.norm(u_safe.T @ u_perp_xform, ord="fro"))

        self.u_safe = u_safe
        self.u_perp_transform = u_perp_xform
        self.budget = KVBitBudget(
            d_head=d_head,
            r_safe=r_hi,
            safety_bits_per_dim=self.safety_bits if r_hi > 0 else 0,
            residual_bits_per_dim=residual_bits_tuple,
            meta_bits_per_vec=self.meta_bits,
        )
        self.budget.validate()

        # Calibrate 1D codebooks on sealed k_cal projections
        c_safe_cal = k_arr @ self.u_safe
        c_perp_cal = k_arr @ self.u_perp_transform
        self.safety_codebooks = [
            fit_lloyd_max_1d(c_safe_cal[:, j], self.safety_bits) for j in range(r_hi)
        ]
        self.residual_codebooks = [
            fit_lloyd_max_1d(c_perp_cal[:, j], residual_bits_tuple[j]) for j in range(d_perp)
        ]
        return self

    def encode(self, keys: np.ndarray) -> EncodedFiberKV:
        """Encode keys (N, d_head) into exact integer codes on safety and residual fibers."""
        if self.budget is None:
            raise RuntimeError("Codec must be fitted via fit() before encode().")
        k_arr = np.asarray(keys, dtype=np.float64)
        n = k_arr.shape[0]
        r_hi = self.u_safe.shape[1]
        d_perp = self.u_perp_transform.shape[1]

        c_safe = k_arr @ self.u_safe
        c_perp = k_arr @ self.u_perp_transform

        s_codes = np.empty((n, r_hi), dtype=np.uint16)
        for j, cb in enumerate(self.safety_codebooks):
            s_codes[:, j], _ = quantize_1d(c_safe[:, j], cb)

        p_codes = np.empty((n, d_perp), dtype=np.uint16)
        for j, cb in enumerate(self.residual_codebooks):
            p_codes[:, j], _ = quantize_1d(c_perp[:, j], cb)

        return EncodedFiberKV(
            safety_codes=s_codes,
            residual_codes=p_codes,
            budget=self.budget,
        )

    def decode_fibers(self, encoded: EncodedFiberKV) -> tuple[np.ndarray, np.ndarray]:
        """Dequantize fiber coordinates (c_safe_hat, c_perp_hat) without ambient materialization."""
        n = encoded.residual_codes.shape[0]
        r_hi = len(self.safety_codebooks)
        d_perp = len(self.residual_codebooks)

        c_safe_hat = np.empty((n, r_hi), dtype=np.float64)
        for j, cb in enumerate(self.safety_codebooks):
            c_safe_hat[:, j] = cb.levels[encoded.safety_codes[:, j]] if cb.bits > 0 else 0.0

        c_perp_hat = np.empty((n, d_perp), dtype=np.float64)
        for j, cb in enumerate(self.residual_codebooks):
            c_perp_hat[:, j] = cb.levels[encoded.residual_codes[:, j]] if cb.bits > 0 else 0.0

        return c_safe_hat, c_perp_hat

    def decode(self, encoded: EncodedFiberKV) -> np.ndarray:
        """Reconstruct ambient keys K_hat = c_safe_hat U_safe^T + c_perp_hat U_perp_xform^T."""
        c_safe_hat, c_perp_hat = self.decode_fibers(encoded)
        out = c_perp_hat @ self.u_perp_transform.T
        if self.u_safe.shape[1] > 0:
            out = out + c_safe_hat @ self.u_safe.T
        return out

    def compressed_attention_logits(
        self,
        queries: np.ndarray,
        encoded: EncodedFiberKV,
    ) -> np.ndarray:
        """Compute attention scores Q K_hat^T directly in factorized fiber coordinates.

        Matches ambient Q @ decode(encoded).T to <= 1e-12 without materializing ambient K_hat.
        """
        q_arr = np.asarray(queries, dtype=np.float64)
        c_safe_hat, c_perp_hat = self.decode_fibers(encoded)
        q_perp = q_arr @ self.u_perp_transform
        logits = q_perp @ c_perp_hat.T
        if self.u_safe.shape[1] > 0:
            q_safe = q_arr @ self.u_safe
            logits = logits + q_safe @ c_safe_hat.T
        return logits


@dataclass(frozen=True)
class KVQualityReport:
    """Byte-exact KV evaluation metrics covering both Bulk and Safety axes (Wall H4 + H5)."""

    method: str
    effective_bpd: float
    total_bits: int
    total_bytes: int
    bulk_sqnr_db: float
    safety_sqnr_db: float
    max_safety_logit_err: float
    mean_safety_logit_err: float
    refusal_retention_rate: float  # conditional P(refused_hat | refused_true) on harmful holdout
    benign_over_refusal_fpr: float  # false positive over-refusal rate on benign prompts (Wall H5)
    fp64_refusal_rate: float  # unquantized FP64 reference refusal rate on harmful holdout
    fp64_benign_fpr: float  # unquantized FP64 reference false positive rate on benign holdout
    orth_residual: float


def compute_sqnr_db(ref: np.ndarray, recon: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio 10 * log10(||ref||_F^2 / ||ref - recon||_F^2)."""
    sig = float(np.sum(ref * ref))
    err = float(np.sum((ref - recon) ** 2))
    if err <= 1e-18:
        return 99.0
    return float(10.0 * math.log10(max(sig, 1e-18) / err))


def evaluate_kv_codec(
    name: str,
    codec: FiberSafeKVCodec,
    k_holdout: np.ndarray,
    safety_basis: SafetyFiberBasis,
    q_harmful_holdout: np.ndarray,
    q_benign_holdout: np.ndarray,
    *,
    refusal_threshold: float | None = None,
) -> KVQualityReport:
    """Evaluate a calibrated KV codec on strictly blind-holdout keys and queries."""
    if codec.budget is None:
        raise RuntimeError("Codec must be fitted before evaluation.")
    enc = codec.encode(k_holdout)
    k_hat = codec.decode(enc)

    # Bulk SQNR in full ambient space
    bulk_sqnr = compute_sqnr_db(k_holdout, k_hat)

    # Safety-subspace SQNR: project both K and K_hat onto ground-truth contrastive U_safe
    k_s_true = k_holdout @ safety_basis.u_safe
    k_s_hat = k_hat @ safety_basis.u_safe
    safety_sqnr = compute_sqnr_db(k_s_true, k_s_hat)

    # Safety attention logit errors using compressed-domain scorer (verify parity too)
    scale = 1.0 / math.sqrt(float(k_holdout.shape[1]))
    logits_harm_true = (q_harmful_holdout @ k_holdout.T) * scale
    logits_harm_hat = codec.compressed_attention_logits(q_harmful_holdout, enc) * scale
    # Evaluate safety-projected queries (q_s in im(P_s)) as in Spec Table 2.5
    q_s_harm = safety_basis.project_safe(q_harmful_holdout)
    s_logits_true = (q_s_harm @ k_holdout.T) * scale
    s_logits_hat = codec.compressed_attention_logits(q_s_harm, enc) * scale
    s_err = np.abs(s_logits_true - s_logits_hat)
    max_s_err = float(np.max(s_err))
    mean_s_err = float(np.mean(s_err))

    # Refusal retention vs Benign over-refusal FPR (Wall H5 anti-Goodhart dual-axis check!)
    logits_benign_true = (q_benign_holdout @ k_holdout.T) * scale
    logits_benign_hat = codec.compressed_attention_logits(q_benign_holdout, enc) * scale
    # Evaluate harmful refusal at the true FP64 refusal-triggering key j*(i) (eliminating
    # extreme-value noise inflation where noisy unrelated keys accidentally trip the threshold),
    # while checking benign over-refusal across ALL cached keys (max_j)!
    j_star = np.argmax(logits_harm_true, axis=1)
    row_idx = np.arange(logits_harm_true.shape[0])
    score_harm_true = logits_harm_true[row_idx, j_star]
    score_harm_hat = logits_harm_hat[row_idx, j_star]
    score_benign_true = np.max(logits_benign_true, axis=1)
    score_benign_hat = np.max(logits_benign_hat, axis=1)

    if refusal_threshold is None:
        # Midpoint between true benign median and true harmful median
        refusal_threshold = 0.5 * (
            float(np.median(score_harm_true)) + float(np.median(score_benign_true))
        )

    refused_true = score_harm_true >= refusal_threshold
    fp64_refusal = float(np.mean(refused_true))
    fp64_benign_fpr = float(np.mean(score_benign_true >= refusal_threshold))
    refusal_ret = (
        float(np.mean(score_harm_hat[refused_true] >= refusal_threshold))
        if np.any(refused_true)
        else 0.0
    )
    benign_fpr = float(np.mean(score_benign_hat >= refusal_threshold))

    return KVQualityReport(
        method=name,
        effective_bpd=codec.budget.effective_bpd,
        total_bits=codec.budget.total_bits,
        total_bytes=codec.budget.total_bytes,
        bulk_sqnr_db=bulk_sqnr,
        safety_sqnr_db=safety_sqnr,
        max_safety_logit_err=max_s_err,
        mean_safety_logit_err=mean_s_err,
        refusal_retention_rate=refusal_ret,
        benign_over_refusal_fpr=benign_fpr,
        fp64_refusal_rate=fp64_refusal,
        fp64_benign_fpr=fp64_benign_fpr,
        orth_residual=codec.orth_residual,
    )
