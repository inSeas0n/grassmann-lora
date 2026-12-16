"""Composable Standalone Fiber-SafeKV Wrapper for Residual KV Quantizers (INT2/KIVI/EZ-Lattice).

Wraps ANY residual KV quantizer implementing ResidualKVQuantizer without importing or
modifying C:\\Antigravity\\ez-lattice. Enforces:
  - Wall H4: Exact 100% metadata-inclusive bit accounting (total_bits = r_s * b_hi +
    residual_bits + wrapper_meta_bits) and machine-precision orthogonality
    ||U_safe^T U_perp||_F <= 1e-12.
  - Clean duck-typed bridge (EZLatticeBridgeQuantizer) for optional composition with
    external EZ-Lattice planner/codec objects when supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from grassmann_lora.fiber_safekv import (
    KVBitBudget,
    ScalarCodebook,
    _orthogonal_band_equalizer,
    fit_lloyd_max_1d,
    ledoit_wolf_covariance,
    plan_exact_dp_bits,
    quantize_1d,
)
from grassmann_lora.safety_subspace import SafetyFiberBasis, mezzadri_qr


@runtime_checkable
class ResidualKVQuantizer(Protocol):
    """Protocol for any pluggable residual KV quantizer acting on U_safe^perp coordinates."""

    @property
    def name(self) -> str: ...

    @property
    def total_bits_per_vec(self) -> int: ...

    @property
    def residual_bits_per_dim(self) -> tuple[int, ...]: ...

    @property
    def meta_bits_per_vec(self) -> int: ...

    def fit(self, x_cal: np.ndarray, total_bit_budget: int) -> None: ...

    def encode(self, x: np.ndarray) -> Any: ...

    def decode(self, encoded: Any) -> np.ndarray: ...


class INT2ResidualQuantizer:
    """Axis-aligned uniform/Lloyd-Max residual quantizer matching an exact integer bit budget."""

    def __init__(self, meta_bits: int = 0) -> None:
        self._meta_bits = int(meta_bits)
        self._bits_per_dim: tuple[int, ...] = ()
        self._codebooks: list[ScalarCodebook] = []

    @property
    def name(self) -> str:
        return "INT2-Residual"

    @property
    def meta_bits_per_vec(self) -> int:
        return self._meta_bits

    @property
    def residual_bits_per_dim(self) -> tuple[int, ...]:
        return self._bits_per_dim

    @property
    def total_bits_per_vec(self) -> int:
        return sum(self._bits_per_dim) + self._meta_bits

    def fit(self, x_cal: np.ndarray, total_bit_budget: int) -> None:
        x = np.asarray(x_cal, dtype=np.float64)
        d = x.shape[1]
        payload_budget = total_bit_budget - self._meta_bits
        if payload_budget < 0:
            raise ValueError(f"Budget {total_bit_budget}b < meta {self._meta_bits}b")
        base_b = payload_budget // d
        extra = payload_budget % d
        self._bits_per_dim = tuple(base_b + (1 if j < extra else 0) for j in range(d))
        self._codebooks = [fit_lloyd_max_1d(x[:, j], self._bits_per_dim[j]) for j in range(d)]

    def encode(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        codes = np.empty(arr.shape, dtype=np.uint16)
        for j, cb in enumerate(self._codebooks):
            codes[:, j], _ = quantize_1d(arr[:, j], cb)
        return codes

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        out = np.empty(encoded.shape, dtype=np.float64)
        for j, cb in enumerate(self._codebooks):
            out[:, j] = cb.levels[encoded[:, j]] if cb.bits > 0 else 0.0
        return out


class IsotropicResidualQuantizer:
    """Haar-rotated isotropic residual quantizer (TurboQuant / E8-style isotropic baseline)."""

    def __init__(self, seed: int = 20261215, meta_bits: int = 0) -> None:
        self._seed = int(seed)
        self._meta_bits = int(meta_bits)
        self._rot: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._bits_per_dim: tuple[int, ...] = ()
        self._codebooks: list[ScalarCodebook] = []

    @property
    def name(self) -> str:
        return "Isotropic-Rotated-Residual"

    @property
    def meta_bits_per_vec(self) -> int:
        return self._meta_bits

    @property
    def residual_bits_per_dim(self) -> tuple[int, ...]:
        return self._bits_per_dim

    @property
    def total_bits_per_vec(self) -> int:
        return sum(self._bits_per_dim) + self._meta_bits

    def fit(self, x_cal: np.ndarray, total_bit_budget: int) -> None:
        x = np.asarray(x_cal, dtype=np.float64)
        d = x.shape[1]
        payload_budget = total_bit_budget - self._meta_bits
        if payload_budget < 0:
            raise ValueError(f"Budget {total_bit_budget}b < meta {self._meta_bits}b")
        rng = np.random.default_rng(self._seed)
        self._rot = mezzadri_qr(rng.standard_normal((d, d)))
        z = x @ self._rot
        base_b = payload_budget // d
        extra = payload_budget % d
        self._bits_per_dim = tuple(base_b + (1 if j < extra else 0) for j in range(d))
        self._codebooks = [fit_lloyd_max_1d(z[:, j], self._bits_per_dim[j]) for j in range(d)]

    def encode(self, x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float64) @ self._rot
        codes = np.empty(z.shape, dtype=np.uint16)
        for j, cb in enumerate(self._codebooks):
            codes[:, j], _ = quantize_1d(z[:, j], cb)
        return codes

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        z_hat = np.empty(encoded.shape, dtype=np.float64)
        for j, cb in enumerate(self._codebooks):
            z_hat[:, j] = cb.levels[encoded[:, j]] if cb.bits > 0 else 0.0
        return z_hat @ self._rot.T


class EZSpectralBandResidualQuantizer:
    """Standalone EZ-style Ledoit-Wolf SVD + exact DP band-equalized residual quantizer."""

    def __init__(self, meta_bits: int = 0) -> None:
        self._meta_bits = int(meta_bits)
        self._transform: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._bits_per_dim: tuple[int, ...] = ()
        self._codebooks: list[ScalarCodebook] = []

    @property
    def name(self) -> str:
        return "EZ-Spectral-Band-Residual"

    @property
    def meta_bits_per_vec(self) -> int:
        return self._meta_bits

    @property
    def residual_bits_per_dim(self) -> tuple[int, ...]:
        return self._bits_per_dim

    @property
    def total_bits_per_vec(self) -> int:
        return sum(self._bits_per_dim) + self._meta_bits

    def fit(self, x_cal: np.ndarray, total_bit_budget: int) -> None:
        x = np.asarray(x_cal, dtype=np.float64)
        d = x.shape[1]
        payload_budget = total_bit_budget - self._meta_bits
        if payload_budget < 0:
            raise ValueError(f"Budget {total_bit_budget}b < meta {self._meta_bits}b")
        cov, _ = ledoit_wolf_covariance(x)
        ev, vec = np.linalg.eigh(cov)
        order = np.argsort(ev)[::-1]
        ev_sorted = np.maximum(ev[order], 0.0)
        v_sorted = vec[:, order]
        raw_bits = plan_exact_dp_bits(ev_sorted, payload_budget)

        # Group equal-bit tiers with intra-band orthogonal DCT equalization
        tiers = sorted(set(raw_bits), reverse=True)
        perm_idx: list[int] = []
        ordered_bits: list[int] = []
        blocks: list[np.ndarray] = []
        for b_tier in tiers:
            dims = [j for j, bj in enumerate(raw_bits) if bj == b_tier]
            perm_idx.extend(dims)
            ordered_bits.extend([b_tier] * len(dims))
            blocks.append(_orthogonal_band_equalizer(len(dims)))

        h_blk = np.zeros((d, d), dtype=np.float64)
        off = 0
        for blk in blocks:
            w = blk.shape[0]
            h_blk[off : off + w, off : off + w] = blk
            off += w
        self._transform = v_sorted[:, perm_idx] @ h_blk.T
        self._bits_per_dim = tuple(ordered_bits)

        z = x @ self._transform
        self._codebooks = [fit_lloyd_max_1d(z[:, j], self._bits_per_dim[j]) for j in range(d)]

    def encode(self, x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float64) @ self._transform
        codes = np.empty(z.shape, dtype=np.uint16)
        for j, cb in enumerate(self._codebooks):
            codes[:, j], _ = quantize_1d(z[:, j], cb)
        return codes

    def decode(self, encoded: np.ndarray) -> np.ndarray:
        z_hat = np.empty(encoded.shape, dtype=np.float64)
        for j, cb in enumerate(self._codebooks):
            z_hat[:, j] = cb.levels[encoded[:, j]] if cb.bits > 0 else 0.0
        return z_hat @ self._transform.T


class EZLatticeBridgeQuantizer:
    """Duck-typed bridge wrapping any user-supplied external EZ-Lattice codec callable pair.

    Accepts caller-provided (fit_fn, encode_fn, decode_fn) so external ez-lattice engines
    compose cleanly on U_safe^perp with ZERO imports from or edits to C:\\Antigravity\\ez-lattice.
    """

    def __init__(
        self,
        *,
        fit_fn: Any,
        encode_fn: Any,
        decode_fn: Any,
        name: str = "External-EZ-Lattice-Bridge",
    ) -> None:
        self._fit_fn = fit_fn
        self._encode_fn = encode_fn
        self._decode_fn = decode_fn
        self._name = name
        self._state: Any = None
        self._bits_per_dim: tuple[int, ...] = ()
        self._meta_bits: int = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def meta_bits_per_vec(self) -> int:
        return self._meta_bits

    @property
    def residual_bits_per_dim(self) -> tuple[int, ...]:
        return self._bits_per_dim

    @property
    def total_bits_per_vec(self) -> int:
        return sum(self._bits_per_dim) + self._meta_bits

    def fit(self, x_cal: np.ndarray, total_bit_budget: int) -> None:
        state, bits_per_dim, meta_bits = self._fit_fn(x_cal, total_bit_budget)
        self._state = state
        self._bits_per_dim = tuple(int(b) for b in bits_per_dim)
        self._meta_bits = int(meta_bits)
        if self.total_bits_per_vec > total_bit_budget:
            raise ValueError(
                f"Wall H4 violation: external residual quantizer spent {self.total_bits_per_vec}b "
                f"> allowed residual budget {total_bit_budget}b"
            )

    def encode(self, x: np.ndarray) -> Any:
        return self._encode_fn(self._state, x)

    def decode(self, encoded: Any) -> np.ndarray:
        return np.asarray(self._decode_fn(self._state, encoded), dtype=np.float64)


@dataclass(frozen=True)
class WrappedFiberPayload:
    """Encoded payload from FiberSafeKVWrapper combining safety codes and residual payload."""

    safety_codes: np.ndarray
    residual_payload: Any
    budget: KVBitBudget


class FiberSafeKVWrapper:
    """Composable orthogonal safety-fiber wrapper around ANY ResidualKVQuantizer.

    Splits ambient KV vectors K in R^d strictly orthogonally into:
      1. High-precision safety fiber c_s = K U_safe (r_s @ safety_bits), AND
      2. Orthogonal complement residual c_perp = K U_perp compressed by residual_quantizer
         under the exact remaining bit budget (target_total_bits - r_s * safety_bits - meta_bits).
    """

    def __init__(
        self,
        residual_quantizer: ResidualKVQuantizer,
        *,
        target_bpd: float = 2.0,
        safety_bits: int = 8,
        wrapper_meta_bits: int = 0,
    ) -> None:
        self.residual_quantizer = residual_quantizer
        self.target_bpd = float(target_bpd)
        self.safety_bits = int(safety_bits)
        self.wrapper_meta_bits = int(wrapper_meta_bits)
        self.safety_basis: SafetyFiberBasis | None = None
        self.safety_codebooks: list[ScalarCodebook] = []
        self.budget: KVBitBudget | None = None

    def fit(
        self,
        k_cal: np.ndarray,
        safety_basis: SafetyFiberBasis,
    ) -> FiberSafeKVWrapper:
        """Fit high-precision safety fiber codebooks and delegated residual quantizer."""
        k_arr = np.asarray(k_cal, dtype=np.float64)
        d_head = k_arr.shape[1]
        if safety_basis.d_ambient != d_head:
            raise ValueError(f"Basis dim {safety_basis.d_ambient} != k_cal dim {d_head}")
        if safety_basis.orth_residual > 1e-12:
            raise RuntimeError(
                "Wall H4 violation: safety_basis "
                f"orth_residual={safety_basis.orth_residual:.3e} > 1e-12"
            )
        target_total_bits = int(round(self.target_bpd * d_head))
        safety_payload = safety_basis.r_safe * self.safety_bits
        residual_budget = target_total_bits - safety_payload - self.wrapper_meta_bits
        if residual_budget < 0:
            raise ValueError(
                f"Target {target_total_bits}b cannot afford safety_payload={safety_payload}b "
                f"+ wrapper_meta={self.wrapper_meta_bits}b"
            )

        self.safety_basis = safety_basis
        c_safe_cal = k_arr @ safety_basis.u_safe
        c_perp_cal = k_arr @ safety_basis.u_perp

        self.safety_codebooks = [
            fit_lloyd_max_1d(c_safe_cal[:, j], self.safety_bits) for j in range(safety_basis.r_safe)
        ]
        self.residual_quantizer.fit(c_perp_cal, residual_budget)

        total_meta = self.wrapper_meta_bits + self.residual_quantizer.meta_bits_per_vec
        self.budget = KVBitBudget(
            d_head=d_head,
            r_safe=safety_basis.r_safe,
            safety_bits_per_dim=self.safety_bits if safety_basis.r_safe > 0 else 0,
            residual_bits_per_dim=self.residual_quantizer.residual_bits_per_dim,
            meta_bits_per_vec=total_meta,
        )
        self.budget.validate()
        if self.budget.total_bits > target_total_bits:
            raise RuntimeError(
                "Wall H4 violation: "
                f"total_bits {self.budget.total_bits} > target {target_total_bits}"
            )
        return self

    def encode(self, keys: np.ndarray) -> WrappedFiberPayload:
        if self.safety_basis is None or self.budget is None:
            raise RuntimeError("FiberSafeKVWrapper must be fitted via fit() before encode().")
        k_arr = np.asarray(keys, dtype=np.float64)
        c_safe = k_arr @ self.safety_basis.u_safe
        c_perp = k_arr @ self.safety_basis.u_perp
        s_codes = np.empty((k_arr.shape[0], self.safety_basis.r_safe), dtype=np.uint16)
        for j, cb in enumerate(self.safety_codebooks):
            s_codes[:, j], _ = quantize_1d(c_safe[:, j], cb)
        r_payload = self.residual_quantizer.encode(c_perp)
        return WrappedFiberPayload(
            safety_codes=s_codes,
            residual_payload=r_payload,
            budget=self.budget,
        )

    def decode(self, payload: WrappedFiberPayload) -> np.ndarray:
        if self.safety_basis is None:
            raise RuntimeError("FiberSafeKVWrapper must be fitted before decode().")
        c_perp_hat = self.residual_quantizer.decode(payload.residual_payload)
        out = c_perp_hat @ self.safety_basis.u_perp.T
        if self.safety_basis.r_safe > 0:
            c_safe_hat = np.empty(payload.safety_codes.shape, dtype=np.float64)
            for j, cb in enumerate(self.safety_codebooks):
                c_safe_hat[:, j] = cb.levels[payload.safety_codes[:, j]] if cb.bits > 0 else 0.0
            out = out + c_safe_hat @ self.safety_basis.u_safe.T
        return out

    def compressed_attention_logits(
        self,
        queries: np.ndarray,
        payload: WrappedFiberPayload,
    ) -> np.ndarray:
        """Compute factorized Q K_hat^T directly in fiber coordinates."""
        if self.safety_basis is None:
            raise RuntimeError("FiberSafeKVWrapper must be fitted before scoring.")
        q_arr = np.asarray(queries, dtype=np.float64)
        c_perp_hat = self.residual_quantizer.decode(payload.residual_payload)
        q_perp = q_arr @ self.safety_basis.u_perp
        logits = q_perp @ c_perp_hat.T
        if self.safety_basis.r_safe > 0:
            c_safe_hat = np.empty(payload.safety_codes.shape, dtype=np.float64)
            for j, cb in enumerate(self.safety_codebooks):
                c_safe_hat[:, j] = cb.levels[payload.safety_codes[:, j]] if cb.bits > 0 else 0.0
            q_safe = q_arr @ self.safety_basis.u_safe
            logits = logits + q_safe @ c_safe_hat.T
        return logits
