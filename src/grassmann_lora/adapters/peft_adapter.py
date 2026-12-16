"""Drop-in Hugging Face PEFT-compatible GTR-Grassmann & Gr-Merge Standalone Adapter.

Operates cleanly in pure NumPy at 0 B GPU (Phase 0/1) and seamlessly supports optional
PyTorch tensors/modules when torch is installed in Phase 2 without introducing a hard
torch dependency or modifying any external repository.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from grassmann_lora.gr_merge import MergeEvalMetrics, gr_merge_adapters
from grassmann_lora.gtr_stella import (
    cayley_retract,
    chordal_distance,
    project_to_gtr_ball,
    qr_retract,
)
from grassmann_lora.packers import (
    GrassmannAnchorBank,
    build_kronecker_lifted_bank,
    pack_grassmann_riemannian,
)
from grassmann_lora.safety_subspace import SafetyFiberBasis


def _try_import_torch() -> Any | None:
    try:
        pkg: Any = importlib.import_module("torch")
        return pkg
    except ImportError:
        return None


@dataclass(frozen=True)
class GTRGrassmannConfig:
    """PEFT-style configuration for Fibered GTR-Grassmann / StelLA LoRA adapters."""

    r: int = 16
    lora_alpha: float = 32.0
    tau_ratio: float = 0.25
    r_safe: int = 4
    retraction: str = "cayley"  # "cayley" | "qr"
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    use_kronecker_seed: bool = False
    seed: int = 20261215

    @property
    def scaling(self) -> float:
        return self.lora_alpha / float(self.r)

    def validate(self) -> None:
        if self.r < 1:
            raise ValueError(f"Rank r must be >= 1, got {self.r}")
        if not (0.0 <= self.tau_ratio < 0.5):
            raise ValueError(
                f"tau_ratio={self.tau_ratio} must lie in [0, 0.5) for Lean T2 separation guarantee"
            )
        if self.retraction not in {"cayley", "qr"}:
            raise ValueError(f"Unknown retraction '{self.retraction}'; use 'cayley' or 'qr'")


class GTRStelLALinear:
    """Drop-in linear adapter layer enforcing DeltaW = scale * U_t S_t V_t^T with
    exact safety-nullspace containment (P_s U_t = 0) and Geodesic Trust Region
    d_c(P_t, Pbar_t) <= tau < 0.5 * delta_min.

    Works on NumPy arrays at 0 B GPU and exports standard PEFT (lora_B, lora_A) pairs
    where lora_B = U_t @ S_t and lora_A = V_t^T (or U_t, S_t @ V_t^T).
    """

    def __init__(
        self,
        base_weight: np.ndarray,
        u_anchor: np.ndarray,
        config: GTRGrassmannConfig,
        *,
        d_min: float,
        safety_basis: SafetyFiberBasis | None = None,
        bias: np.ndarray | None = None,
    ) -> None:
        config.validate()
        w0 = np.asarray(base_weight, dtype=np.float64)
        if w0.ndim != 2:
            raise ValueError(f"Expected 2D base_weight (d_out, d_in), got {w0.shape}")
        d_out, d_in = w0.shape
        anchor = np.asarray(u_anchor, dtype=np.float64)
        if anchor.shape != (d_out, config.r):
            raise ValueError(f"u_anchor shape {anchor.shape} != expected ({d_out}, {config.r})")

        self.config = config
        self.base_weight = w0.copy()
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64).copy()
        self.safety_basis = safety_basis
        self.d_min = float(d_min)
        self.tau = config.tau_ratio * self.d_min

        # Deflate anchor into U_safe^perp so initial state is exact 0.0 leak
        self.u_anchor = (
            safety_basis.deflate_frame(anchor) if safety_basis is not None else anchor.copy()
        )
        self.u_frame = self.u_anchor.copy()
        # StelLA factorization: DeltaW = scaling * U @ S @ Vt
        # Initialize S = 0 so initial forward pass is exact identity with base_weight
        self.s_core = np.zeros((config.r, config.r), dtype=np.float64)
        rng = np.random.default_rng(config.seed)
        q_v, _ = np.linalg.qr(rng.standard_normal((d_in, config.r)), mode="reduced")
        self.vt_right = q_v.T  # shape (r, d_in)

    @property
    def delta_weight(self) -> np.ndarray:
        """Return effective LoRA weight update DeltaW = scaling * U @ S @ V^T."""
        return self.config.scaling * (self.u_frame @ self.s_core @ self.vt_right)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute y = x @ (W_0 + DeltaW)^T + bias for batched inputs x of shape (..., d_in)."""
        x_arr = np.asarray(x, dtype=np.float64)
        y = x_arr @ self.base_weight.T
        # Factorized low-rank forward path: (x @ V) @ S^T @ U^T
        low_rank = ((x_arr @ self.vt_right.T) @ self.s_core.T) @ self.u_frame.T
        y = y + self.config.scaling * low_rank
        if self.bias is not None:
            y = y + self.bias
        return y

    def step_riemannian(
        self,
        grad_u: np.ndarray,
        grad_s: np.ndarray,
        grad_vt: np.ndarray,
        lr: float,
    ) -> tuple[float, float]:
        """Perform one Riemannian GTR-StelLA descent step in B_c(anchor, tau) cap U_safe^perp.

        Returns (measured_anchor_dc, safety_leak_norm).
        """
        g_u = np.asarray(grad_u, dtype=np.float64)
        if self.safety_basis is not None:
            g_u = self.safety_basis.deflate_column_matrix(g_u)

        retract_fn = cayley_retract if self.config.retraction == "cayley" else qr_retract
        u_try = retract_fn(self.u_frame, g_u, lr)
        self.u_frame = project_to_gtr_ball(
            u_try,
            self.u_anchor,
            self.tau,
            safety_basis=self.safety_basis,
        )
        self.s_core = self.s_core - lr * np.asarray(grad_s, dtype=np.float64)
        self.vt_right = self.vt_right - lr * np.asarray(grad_vt, dtype=np.float64)

        dc = chordal_distance(self.u_frame, self.u_anchor)
        leak = (
            self.safety_basis.safety_leak_norm(self.delta_weight)
            if self.safety_basis is not None
            else 0.0
        )
        return dc, leak

    def export_lora_ba(self) -> tuple[np.ndarray, np.ndarray]:
        """Export standard PEFT (lora_B, lora_A) pair such that scaling * B @ A == delta_weight."""
        lora_b = self.u_frame @ self.s_core
        lora_a = self.vt_right.copy()
        return lora_b, lora_a

    def load_from_lora_ba(self, lora_b: np.ndarray, lora_a: np.ndarray) -> tuple[float, float]:
        """Project an off-the-shelf PEFT (lora_B, lora_A) into this layer's GTR ball & nullspace."""
        raw_delta = self.config.scaling * (
            np.asarray(lora_b, dtype=np.float64) @ np.asarray(lora_a, dtype=np.float64)
        )
        w_perp = (
            self.safety_basis.deflate_column_matrix(raw_delta)
            if self.safety_basis is not None
            else raw_delta
        )
        u_svd, _, _ = np.linalg.svd(w_perp, full_matrices=False)
        self.u_frame = project_to_gtr_ball(
            u_svd[:, : self.config.r],
            self.u_anchor,
            self.tau,
            safety_basis=self.safety_basis,
        )
        m_opt = (self.u_frame.T @ w_perp) / self.config.scaling
        u_m, s_vals, vt = np.linalg.svd(m_opt, full_matrices=False)
        self.u_frame = self.u_frame @ u_m
        if self.safety_basis is not None:
            self.u_frame = self.safety_basis.deflate_frame(self.u_frame)
        self.s_core = np.diag(s_vals)
        self.vt_right = vt
        dc = chordal_distance(self.u_frame, self.u_anchor)
        leak = (
            self.safety_basis.safety_leak_norm(self.delta_weight)
            if self.safety_basis is not None
            else 0.0
        )
        return dc, leak

    def to_torch_state_dict(self) -> dict[str, Any]:
        """Optional PyTorch PEFT state_dict export (requires torch only when explicitly called)."""
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("PyTorch is not installed in this 0 B-GPU Phase 0 environment.")
        lora_b, lora_a = self.export_lora_ba()
        return {
            "lora_B.weight": torch.from_numpy(lora_b.copy()),
            "lora_A.weight": torch.from_numpy(lora_a.copy()),
            "gtr_anchor_U": torch.from_numpy(self.u_anchor.copy()),
        }


class GrMergePEFTAdapter:
    """Post-hoc Gr-Merge adapter for merging off-the-shelf PEFT LoRA state dicts.

    Accepts a mapping {adapter_name: {layer_name: (lora_B, lora_A)}} and merges each
    layer strictly inside U_safe^perp with certified GTR post-training separation.
    """

    def __init__(self, config: GTRGrassmannConfig) -> None:
        config.validate()
        self.config = config

    def merge_layer_adapters(
        self,
        lora_pairs: list[tuple[np.ndarray, np.ndarray]],
        *,
        safety_basis: SafetyFiberBasis | None = None,
        anchor_bank: GrassmannAnchorBank | None = None,
        weights: np.ndarray | None = None,
    ) -> MergeEvalMetrics:
        """Merge K off-the-shelf (lora_B, lora_A) pairs for one linear layer."""
        k = len(lora_pairs)
        if k < 2:
            raise ValueError(f"Need at least 2 adapters to merge, got {k}")
        deltas = np.stack(
            [
                self.config.scaling
                * (np.asarray(b, dtype=np.float64) @ np.asarray(a, dtype=np.float64))
                for b, a in lora_pairs
            ],
            axis=0,
        )
        d_out = deltas.shape[1]
        d_prime = safety_basis.d_prime if safety_basis is not None else d_out

        bank = anchor_bank
        if bank is None:
            if (
                self.config.use_kronecker_seed
                and self.config.r % 2 == 0
                and (self.config.r // 2) * 16 <= d_prime
                and k <= 49
            ):
                bank = build_kronecker_lifted_bank(
                    k=k,
                    target_r=self.config.r,
                    d_prime=d_prime,
                    safety_basis=safety_basis,
                )
            else:
                bank = pack_grassmann_riemannian(
                    k=k,
                    r=self.config.r,
                    d_prime=d_prime,
                    safety_basis=safety_basis,
                    seed=self.config.seed,
                )

        return gr_merge_adapters(
            deltas,
            bank,
            safety_basis=safety_basis,
            tau_ratio=self.config.tau_ratio,
            weights=weights,
            retraction=self.config.retraction,
            method_name="Gr-Merge-PEFT",
        )
