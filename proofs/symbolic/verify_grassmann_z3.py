"""Automated Z3 QF_NRA + SymPy + Read-Only Grassmannian-Records Verification Suite.

Implements Tier 1b formal checks for Grassmann-LoRA (Phase 0, strictly 0 B GPU):
  1. SymPy exact algebraic identities (0 residual): Kronecker lift invariance,
     Rankin/Conway-Hardin-Sloane simplex bound, 3x3 symbolic Cayley orthogonality,
     and Fiber-SafeKV Pythagorean zero-cross-leakage decomposition.
  2. Z3 QF_NRA proofs with mandatory anti-vacuity gates (sat(hypotheses) BEFORE
     unsat(hypotheses & ~claim), fail-closed on z3.unknown) plus sharp sat
     negative-control counterexample witnesses.
  3. Read-only SHA-256, exact-integer/rational projector, and Wall H3 spectral-norm
     audit of archived grassmannian-records seeds (zero edits to peer repos).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
import z3

DEFAULT_RECORDS_DIR = Path(
    os.environ.get(
        "GRASSMANN_RECORDS_DIR",
        str(Path(__file__).resolve().parents[2] / "data" / "packings"),
    )
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    category: str
    passed: bool
    status: str
    detail: str


def _assert_z3_proof(
    name: str,
    hypotheses: Any,
    claim: Any,
    timeout_ms: int = 10_000,
) -> CheckResult:
    """Enforce anti-vacuity sat(hypotheses) followed by unsat(hypotheses & ~claim)."""
    s_hyp = z3.Solver()
    s_hyp.set("timeout", timeout_ms)
    s_hyp.add(hypotheses)
    res_hyp = s_hyp.check()
    if res_hyp != z3.sat:
        return CheckResult(
            name=name,
            category="z3_proof",
            passed=False,
            status=f"vacuous_hypotheses:{res_hyp}",
            detail="Hypotheses are not satisfiable (fail-closed anti-vacuity gate).",
        )

    s_neg = z3.Solver()
    s_neg.set("timeout", timeout_ms)
    s_neg.add(hypotheses, z3.Not(claim))
    res_neg = s_neg.check()
    if res_neg != z3.unsat:
        witness = str(s_neg.model()) if res_neg == z3.sat else str(res_neg)
        return CheckResult(
            name=name,
            category="z3_proof",
            passed=False,
            status=f"failed:{res_neg}",
            detail=f"Negated claim not unsat: {witness}",
        )
    return CheckResult(
        name=name,
        category="z3_proof",
        passed=True,
        status="unsat_verified",
        detail="assumptions_consistent=sat; negated_claim=unsat",
    )


def _assert_z3_witness(
    name: str,
    formula: Any,
    timeout_ms: int = 10_000,
) -> CheckResult:
    """Verify sharpness / negative control via concrete sat witness (fail-closed on unknown)."""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(formula)
    res = s.check()
    if res != z3.sat:
        return CheckResult(
            name=name,
            category="z3_neg_witness",
            passed=False,
            status=f"failed:{res}",
            detail="Expected sat counterexample witness.",
        )
    return CheckResult(
        name=name,
        category="z3_neg_witness",
        passed=True,
        status="sat_witness",
        detail=f"witness={s.model()}",
    )


def run_sympy_certificates() -> list[CheckResult]:
    """Run all 4 exact SymPy symbolic verification certificates (0 residual)."""
    results: list[CheckResult] = []

    # 1. Kronecker Lift Invariance (b = 3 and b = 8 on exact rational rank-1/rank-2 projectors)
    u1 = sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5), 0, 0])
    u2 = sp.Matrix([sp.Rational(1, 1), 0, 0, 0])
    p1 = u1 * u1.T
    p2 = u2 * u2.T
    r0 = sp.Integer(1)
    dc2_base = r0 - (p1 * p2).trace()
    norm_dc2_base = dc2_base / r0
    assert norm_dc2_base == sp.Rational(16, 25), f"Unexpected base norm dc^2: {norm_dc2_base}"

    for b in (3, 8):
        ib = sp.eye(b)
        lp1 = sp.kronecker_product(p1, ib)
        lp2 = sp.kronecker_product(p2, ib)
        idem_res = lp1 * lp1 - lp1
        sym_res = lp1.T - lp1
        tr_res = lp1.trace() - b * r0
        dc2_lift = b * r0 - (lp1 * lp2).trace()
        norm_res = dc2_lift / (b * r0) - norm_dc2_base
        ok = (
            idem_res == sp.zeros(*idem_res.shape)
            and sym_res == sp.zeros(*sym_res.shape)
            and tr_res == 0
            and norm_res == 0
        )
        results.append(
            CheckResult(
                name=f"sympy_kronecker_invariance_b{b}",
                category="sympy",
                passed=ok,
                status="exact_zero_residual" if ok else "residual_nonzero",
                detail=f"b={b}, norm_dc2={norm_dc2_base}, lift_dc2={dc2_lift}",
            )
        )

    # 2. Rankin / Conway-Hardin-Sloane simplex bound & overcomplete floor
    k_sym, r_sym, d_sym, m_ov, dc2_min = sp.symbols("K r d M_ov dc2_min", positive=True, real=True)
    # Sum_{i,j} tr((P_i - (r/d)I)(P_j - (r/d)I))
    # = K * r + K * (K - 1) * avg_ov - K^2 * r^2 / d >= 0
    gram_norm_sq = sp.expand(
        k_sym * r_sym + k_sym * (k_sym - 1) * m_ov - k_sym**2 * r_sym**2 / d_sym
    )
    floor_expr = r_sym * (k_sym * r_sym - d_sym) / (d_sym * (k_sym - 1))
    res_floor = sp.cancel(gram_norm_sq.subs(m_ov, floor_expr))
    # Substitute M_ov = r - dc2_min to verify Rankin simplex ceiling
    rankin_ceil = k_sym * r_sym * (d_sym - r_sym) / (d_sym * (k_sym - 1))
    res_rankin = sp.cancel(gram_norm_sq.subs(m_ov, r_sym - rankin_ceil))
    ok_rankin = res_floor == 0 and res_rankin == 0
    results.append(
        CheckResult(
            name="sympy_rankin_and_overcomplete_floor",
            category="sympy",
            passed=ok_rankin,
            status="exact_zero_residual" if ok_rankin else "residual_nonzero",
            detail=f"floor_res={res_floor}, rankin_res={res_rankin}",
        )
    )

    # 3. Exact 3x3 Symbolic Cayley Orthogonality Q = (I - A)(I + A)^{-1}
    a, b_s, c = sp.symbols("a b c", real=True)
    a_mat = sp.Matrix([[0, a, b_s], [-a, 0, c], [-b_s, -c, 0]])
    i3 = sp.eye(3)
    det_m = sp.factor((i3 + a_mat).det())
    q_mat = (i3 - a_mat) * (i3 + a_mat).inv()
    qtq_res = sp.Matrix(3, 3, lambda i, j: sp.cancel((q_mat.T * q_mat - i3)[i, j]))
    qqt_res = sp.Matrix(3, 3, lambda i, j: sp.cancel((q_mat * q_mat.T - i3)[i, j]))
    ok_cayley = (
        det_m == a**2 + b_s**2 + c**2 + 1
        and qtq_res == sp.zeros(3, 3)
        and qqt_res == sp.zeros(3, 3)
    )
    results.append(
        CheckResult(
            name="sympy_cayley_3x3_orthogonality",
            category="sympy",
            passed=ok_cayley,
            status="exact_zero_residual" if ok_cayley else "residual_nonzero",
            detail=f"det(I+A)={det_m}, Q^T Q - I = 0, Q Q^T - I = 0",
        )
    )

    # 4. Fibered Safety-Nullspace & Pythagorean KV Decomposition (exact rational 4D orth split)
    # Orthonormal basis Q = (1/2) * Hadamard_4; first 2 cols = U_safe, last 2 cols = U_perp
    h4 = sp.Rational(1, 2) * sp.Matrix(
        [
            [1, 1, 1, 1],
            [1, -1, 1, -1],
            [1, 1, -1, -1],
            [1, -1, -1, 1],
        ]
    )
    u_safe = h4[:, :2]
    u_perp = h4[:, 2:]
    ps = u_safe * u_safe.T
    pp = u_perp * u_perp.T
    dk = sp.Matrix(sp.symbols("dk0 dk1 dk2 dk3", real=True))
    qs_c = sp.Matrix(sp.symbols("qs0 qs1", real=True))
    qs = u_safe * qs_c
    pyth_res = sp.expand(
        (dk.T * dk)[0, 0] - ((ps * dk).T * (ps * dk))[0, 0] - ((pp * dk).T * (pp * dk))[0, 0]
    )
    leak_res = sp.expand((qs.T * dk)[0, 0] - (qs.T * (ps * dk))[0, 0])
    # Also verify safety-nullspace LoRA P_s (U_perp M x) = 0
    m_sym = sp.Matrix(2, 2, sp.symbols("m00 m01 m10 m11", real=True))
    x_sym = sp.Matrix(sp.symbols("x0 x1", real=True))
    lora_leak = sp.simplify(ps * (u_perp * m_sym * x_sym))
    ok_fiber = pyth_res == 0 and leak_res == 0 and lora_leak == sp.zeros(4, 1)
    results.append(
        CheckResult(
            name="sympy_fibered_pythagorean_zero_leak",
            category="sympy",
            passed=ok_fiber,
            status="exact_zero_residual" if ok_fiber else "residual_nonzero",
            detail=f"pyth_res={pyth_res}, leak_res={leak_res}, lora_leak=0",
        )
    )

    return results


def run_z3_certificates() -> list[CheckResult]:
    """Run Z3 QF_NRA proofs (anti-vacuity + unsat) and sharp sat counterexamples."""
    results: list[CheckResult] = []

    # 1a. GTR Triangle-Inequality Preservation
    d_bar, d_i, d_j, d_ij, dmin, tau = z3.Reals("d_bar d_i d_j d_ij dmin tau")
    hyp_gtr = z3.And(
        d_bar >= dmin,
        d_i >= 0,
        d_j >= 0,
        d_ij >= 0,
        d_i <= tau,
        d_j <= tau,
        tau >= 0,
        2 * tau < dmin,
        # Triangle inequality: d(Pbar_i, Pbar_j) <= d(Pbar_i, P_i) + d(P_i, P_j) + d(P_j, Pbar_j)
        d_bar <= d_i + d_ij + d_j,
    )
    claim_gtr = z3.And(d_ij >= dmin - 2 * tau, d_ij > 0)
    results.append(_assert_z3_proof("z3_gtr_separation_preservation", hyp_gtr, claim_gtr))

    # 1b. GTR Sharp Boundary Collision Negative Control (tau = dmin / 2 -> d_ij = 0 is sat!)
    hyp_gtr_neg = z3.And(
        d_bar >= dmin,
        dmin > 0,
        tau == dmin / 2,
        d_i >= 0,
        d_j >= 0,
        d_i <= tau,
        d_j <= tau,
        d_bar <= d_i + d_ij + d_j,
        d_ij == 0,
    )
    results.append(_assert_z3_witness("z3_neg_gtr_boundary_collision", hyp_gtr_neg))

    # 2a. Overcomplete Impossibility (Kr > d forbids M_ov <= 0)
    k_r, r_r, d_r, m_ov = z3.Reals("K r d M_ov")
    hyp_over = z3.And(
        k_r >= 2,
        r_r > 0,
        d_r > 0,
        k_r * r_r > d_r,
        d_r * (k_r - 1) * m_ov >= r_r * (k_r * r_r - d_r),
    )
    results.append(_assert_z3_proof("z3_overcomplete_forbids_zero_overlap", hyp_over, m_ov > 0))

    # 2b. Undercomplete allows exact orthogonality M_ov == 0 (sat witness)
    hyp_under = z3.And(
        k_r >= 2,
        r_r > 0,
        d_r > 0,
        k_r * r_r <= d_r,
        d_r * (k_r - 1) * m_ov >= r_r * (k_r * r_r - d_r),
        m_ov == 0,
    )
    results.append(_assert_z3_witness("z3_undercomplete_orthogonal_feasible", hyp_under))

    # 3a. Reduced-Dimension d' = d - r_s Rankin Guard
    rs_r, d_prime = z3.Reals("r_s d_prime")
    hyp_red = z3.And(
        k_r >= 2,
        r_r > 0,
        rs_r > 0,
        d_prime == d_r - rs_r,
        d_prime > 0,
        k_r * r_r > d_prime,
        d_prime * (k_r - 1) * m_ov >= r_r * (k_r * r_r - d_prime),
    )
    results.append(_assert_z3_proof("z3_fibered_reduced_dim_rankin_guard", hyp_red, m_ov > 0))

    # 3b. Witness where Kr <= d (ambient looks orthogonal) yet Kr > d - r_s (fails in U_safe^perp)
    hyp_red_trap = z3.And(
        k_r == 8,
        r_r == 16,
        d_r == 128,
        rs_r == 4,
        d_prime == d_r - rs_r,
        k_r * r_r <= d_r,
        k_r * r_r > d_prime,
        d_prime * (k_r - 1) * m_ov >= r_r * (k_r * r_r - d_prime),
    )
    results.append(_assert_z3_witness("z3_reduced_dim_gqa_trap_witness", hyp_red_trap))

    # 4a. Orthogonal Fiber-SafeKV Zero eps_perp Leak
    qs_norm, eps_s, eps_perp, cos_theta, err_logit = z3.Reals(
        "qs_norm eps_s eps_perp cos_theta err_logit"
    )
    hyp_orth_kv = z3.And(
        qs_norm > 0,
        eps_s >= 0,
        eps_perp >= 0,
        cos_theta == 0,
        err_logit >= 0,
        err_logit <= qs_norm * (eps_s + cos_theta * eps_perp),
    )
    results.append(
        _assert_z3_proof(
            "z3_fiber_safekv_zero_eps_perp_leak", hyp_orth_kv, err_logit <= qs_norm * eps_s
        )
    )

    # 4b. Non-orthogonal split blows up safety error >20x (26x witness: cos=1/4, eps_s=.01, ep=1)
    hyp_nonorth_kv = z3.And(
        qs_norm == 1,
        eps_s == z3.Q(1, 100),
        eps_perp == 1,
        cos_theta == z3.Q(1, 4),
        err_logit == qs_norm * (eps_s + cos_theta * eps_perp),
        err_logit > 20 * eps_s,
    )
    results.append(_assert_z3_witness("z3_neg_nonorth_kv_26x_blowup", hyp_nonorth_kv))

    # 5a. Metadata-Inclusive Bitrate Strictly Exceeds b_lo When r_s >= 1, b_hi > b_lo
    d_b, rs_b, bhi, blo, bmeta, beff = z3.Reals("d_b rs_b b_hi b_lo b_meta b_eff")
    hyp_bits = z3.And(
        d_b > 0,
        rs_b >= 1,
        rs_b <= d_b,
        bhi > blo,
        blo >= 0,
        bmeta >= 0,
        beff * d_b == rs_b * bhi + (d_b - rs_b) * blo + bmeta,
    )
    results.append(_assert_z3_proof("z3_metadata_bitrate_strict_above_lo", hyp_bits, beff > blo))

    # 5b. Exact 2.000 bpd Hybrid SafeKV+EZ Budget Conservation Witness
    d1, d2, d3 = z3.Ints("d1 d2 d3")
    hyp_2bpd = z3.And(
        d1 == 16,
        d2 == 68,
        d3 == 40,
        4 + d1 + d2 + d3 == 128,
        4 * 8 + d1 * 3 + d2 * 2 + d3 * 1 == 128 * 2,
    )
    results.append(_assert_z3_witness("z3_hybrid_safekv_ez_2bpd_exact", hyp_2bpd))

    # 6. Wall H3: 2r > d Dimension-Intersection Bound (dim(U cap V) >= 2r - d >= 1)
    dim_u, dim_v, dim_amb, dim_inter, dim_sum = z3.Ints("dim_u dim_v dim_amb dim_inter dim_sum")
    hyp_h3 = z3.And(
        dim_u == dim_v,
        dim_u + dim_v > dim_amb,
        dim_sum <= dim_amb,
        dim_inter == dim_u + dim_v - dim_sum,
    )
    results.append(_assert_z3_proof("z3_dim_intersection_wall_h3", hyp_h3, dim_inter >= 1))

    return results


def _load_packing_frames(path: Path, m: int, r: int) -> np.ndarray:
    """Strictly read-only loader for DSpace@MIT grassmannian-records packings/{m}-{r}-{N}.txt."""
    raw = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != m or raw.shape[0] % r != 0:
        raise ValueError(f"Unexpected packing shape {raw.shape} for ({m}, {r}) in {path}")
    n_sub = raw.shape[0] // r
    frames = raw.reshape(n_sub, r, m)
    # Orthonormalize each frame via QR so projections are machine-precision orthogonal
    orthonorm = np.empty((n_sub, m, r), dtype=np.float64)
    for idx in range(n_sub):
        q, _ = np.linalg.qr(frames[idx].T, mode="reduced")
        orthonorm[idx] = q
    return orthonorm


def _measure_packing_metrics(frames: np.ndarray) -> tuple[float, float]:
    """Return (min_dc2, max_spec) over all distinct pairs i < j."""
    n_sub, _, r = frames.shape
    min_dc2 = math.inf
    max_spec = 0.0
    for i in range(n_sub):
        ui = frames[i]
        for j in range(i + 1, n_sub):
            svals = np.linalg.svd(ui.T @ frames[j], compute_uv=False)
            dc2 = float(r - np.sum(svals * svals))
            spec = float(svals[0])
            if dc2 < min_dc2:
                min_dc2 = dc2
            if spec > max_spec:
                max_spec = spec
    return min_dc2, max_spec


def _exact_int_cert_gr2_16_n49(path: Path) -> tuple[bool, float]:
    """Verify exact arbitrary-precision integer chordal bound on 16-2-49.txt at scale 10^9."""
    scale = 1_000_000_000
    cert_p = 213_542_024_315
    cert_q = 1_000_000_000_000
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [[round(float(tok) * scale) for tok in ln.split(",")] for ln in lines]
    dets: list[int] = []
    p_tildes: list[list[int]] = []
    for i in range(49):
        w0, w1 = rows[2 * i], rows[2 * i + 1]
        g00 = sum(x * x for x in w0)
        g01 = sum(x * y for x, y in zip(w0, w1, strict=True))
        g11 = sum(x * x for x in w1)
        det = g00 * g11 - g01 * g01
        dets.append(det)
        flat: list[int] = []
        for row_idx in range(16):
            a0 = w0[row_idx] * g11 - w1[row_idx] * g01
            a1 = -w0[row_idx] * g01 + w1[row_idx] * g00
            for col_idx in range(16):
                flat.append(a0 * w0[col_idx] + a1 * w1[col_idx])
        p_tildes.append(flat)
    worst_ratio = 0.0
    for i in range(49):
        for j in range(i + 1, 49):
            ov = sum(a * b for a, b in zip(p_tildes[i], p_tildes[j], strict=True))
            dd = dets[i] * dets[j]
            if not (cert_q * ov < cert_p * dd):
                return False, 2.0 - ov / dd
            ratio = ov / dd
            if ratio > worst_ratio:
                worst_ratio = ratio
    return True, 2.0 - worst_ratio


def run_grassmannian_records_audit(records_dir: Path = DEFAULT_RECORDS_DIR) -> list[CheckResult]:
    """Read-only SHA-256, Wall H3 spectral audit, and Kronecker-lift invariance check."""
    results: list[CheckResult] = []
    specs = [
        ("16-2-49.txt", 16, 2, 49, True),
        ("10-4-51.txt", 10, 4, 51, False),
        ("8-4-32.txt", 8, 4, 32, False),
        ("8-4-34.txt", 8, 4, 34, False),
        ("8-4-73.txt", 8, 4, 73, False),
        ("6-3-17.txt", 6, 3, 17, False),
    ]

    for fname, m, r, n_expected, expect_spectral_safe in specs:
        fpath = records_dir / fname
        if not fpath.is_file():
            results.append(
                CheckResult(
                    name=f"records_audit_{fname}",
                    category="records_readonly",
                    passed=False,
                    status="missing_file",
                    detail=f"Not found: {fpath}",
                )
            )
            continue
        sha256 = hashlib.sha256(fpath.read_bytes()).hexdigest()
        frames = _load_packing_frames(fpath, m=m, r=r)
        assert frames.shape == (n_expected, m, r)
        min_dc2, max_spec = _measure_packing_metrics(frames)
        rankin = (n_expected * r * (m - r)) / (m * (n_expected - 1))
        pct_rankin = 100.0 * min_dc2 / rankin

        # Check Wall H3: 2*r >= m seeds MUST hit max_spec ~= 1.0; Gr(2,16) MUST have max_spec < 0.50
        if expect_spectral_safe:
            ok = (2 * r < m) and (max_spec < 0.50) and (pct_rankin > 99.9)
        elif 2 * r >= m:
            ok = max_spec > 0.999
        else:
            ok = pct_rankin > 99.0

        # Verify b = 2 Kronecker lift invariance on first 10 frames (fast exact check)
        sub = frames[:10]
        ib = np.eye(2, dtype=np.float64)
        lifted = np.array([np.kron(u, ib) for u in sub], dtype=np.float64)
        dc2_sub, spec_sub = _measure_packing_metrics(sub)
        dc2_lift, spec_lift = _measure_packing_metrics(lifted)
        lift_dc2_err = abs(dc2_lift / (2 * r) - dc2_sub / r)
        lift_spec_err = abs(spec_lift - spec_sub)
        ok = ok and (lift_dc2_err <= 1e-13) and (lift_spec_err <= 1e-13)

        results.append(
            CheckResult(
                name=f"records_audit_{fname}",
                category="records_readonly",
                passed=ok,
                status="verified" if ok else "failed",
                detail=(
                    f"sha256={sha256[:16]}... min_dc2={min_dc2:.6f} "
                    f"({pct_rankin:.2f}% Rankin) max_spec={max_spec:.4f} "
                    f"b2_lift_err=({lift_spec_err:.1e}, {lift_dc2_err:.1e})"
                ),
            )
        )

    # Exact arbitrary-precision integer projector check on 16-2-49.txt
    p16 = records_dir / "16-2-49.txt"
    if p16.is_file():
        ok_int, min_dc2_int = _exact_int_cert_gr2_16_n49(p16)
        results.append(
            CheckResult(
                name="records_exact_int_gr2_16_n49",
                category="records_readonly",
                passed=ok_int,
                status="exact_int_verified" if ok_int else "failed",
                detail=f"scale=10^9 min_dc2={min_dc2_int:.12f} > 1.786457975685",
            )
        )

    return results


def run_all_checks(records_dir: Path = DEFAULT_RECORDS_DIR) -> list[CheckResult]:
    return (
        run_sympy_certificates()
        + run_z3_certificates()
        + run_grassmannian_records_audit(records_dir)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Grassmann-LoRA SymPy/Z3/Records certs.")
    parser.add_argument("--records-dir", type=Path, default=DEFAULT_RECORDS_DIR)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    results = run_all_checks(args.records_dir)
    passed = sum(1 for r in results if r.passed)
    total = len(results)

    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] {r.category:16s} | {r.name:38s} | {r.status} | {r.detail}")

    print(f"\nSummary: {passed}/{total} symbolic + Z3 + read-only records checks PASSED.")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "passed": passed,
            "total": total,
            "all_passed": passed == total,
            "checks": [asdict(r) for r in results],
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
