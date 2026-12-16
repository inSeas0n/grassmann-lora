"""Command-line interface for Grassmann-LoRA (`grassmann-lora`)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from grassmann_lora.fiber_safekv import FiberSafeKVCodec, evaluate_kv_codec
from grassmann_lora.packers import (
    DEFAULT_RECORDS_DIR,
    build_kronecker_lifted_bank,
    load_grassmannian_record,
    pack_grassmann_riemannian,
)
from grassmann_lora.safety_subspace import (
    extract_contrastive_safety_subspace,
    mezzadri_qr,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cmd_verify_seeds(args: argparse.Namespace) -> int:
    rec_dir = Path(args.records_dir).resolve()
    p_16 = rec_dir / "16-2-49.txt"
    frames, metrics, sha = load_grassmannian_record(p_16, m=16, r=2, require_spectral_safe=True)
    bank = build_kronecker_lifted_bank(k=49, target_r=16, d_prime=128, seed_path=p_16)

    wall_h3_rejections: list[str] = []
    for bad_name, m_dim, r_dim in (("8-4-32.txt", 8, 4), ("6-3-17.txt", 6, 3)):
        try:
            load_grassmannian_record(
                rec_dir / bad_name, m=m_dim, r=r_dim, require_spectral_safe=True
            )
        except ValueError:
            wall_h3_rejections.append(bad_name)

    payload: dict[str, Any] = {
        "records_dir": str(rec_dir),
        "seed_16_2_49_sha256": sha,
        "seed_shape": list(frames.shape),
        "seed_rankin_efficiency": round(metrics.rankin_efficiency, 6),
        "seed_max_spec": round(metrics.max_spec, 6),
        "lifted_gqa_shape": list(bank.frames_ambient.shape),
        "lifted_max_spec": round(bank.metrics.max_spec, 6),
        "wall_h3_rejected_bad_seeds": wall_h3_rejections,
    }
    print(json.dumps(payload, indent=2))
    return 0 if (len(wall_h3_rejections) == 2 and bank.metrics.max_spec < 0.463) else 1


def _make_demo_safety_basis(d: int, r_s: int, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    q_full = mezzadri_qr(rng.standard_normal((d, d)))
    u_true = q_full[:, :r_s]
    u_bulk = q_full[:, r_s:]
    bulk = (rng.standard_normal((128, d - r_s)) * 1.5) @ u_bulk.T
    harm = bulk + (rng.standard_normal((128, r_s)) * 0.6 + 1.0) @ u_true.T
    ben = bulk + (rng.standard_normal((128, r_s)) * 0.05) @ u_true.T
    return extract_contrastive_safety_subspace(harm, ben, r_safe=r_s, paired=True)


def _cmd_pack_demo(args: argparse.Namespace) -> int:
    basis = _make_demo_safety_basis(args.d, args.r_s, args.seed)
    bank = pack_grassmann_riemannian(
        k=args.k,
        r=args.r,
        d_prime=basis.d_prime,
        safety_basis=basis,
        seed=args.seed,
        n_iters=80,
    )
    max_leak = float(
        max(np.linalg.norm(basis.u_safe.T @ f, ord="fro") for f in bank.frames_ambient)
    )
    payload = {
        "k": args.k,
        "r": args.r,
        "d": args.d,
        "r_s": args.r_s,
        "d_prime": basis.d_prime,
        "overcompleteness": round(bank.metrics.overcompleteness, 3),
        "rankin_efficiency": round(bank.metrics.rankin_efficiency, 6),
        "max_spec": round(bank.metrics.max_spec, 6),
        "max_safety_nullspace_leak": max_leak,
    }
    print(json.dumps(payload, indent=2))
    return 0 if max_leak < 1e-12 else 1


def _cmd_safekv_demo(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    d = 128
    r_s = 4
    basis = _make_demo_safety_basis(d, r_s, args.seed)
    scales = np.geomspace(2.0, 0.2, d - r_s)
    k_all = (rng.standard_normal((256, d - r_s)) * scales) @ basis.u_perp.T + (
        rng.standard_normal((256, r_s)) * 0.5
    ) @ basis.u_safe.T
    k_cal, k_hold = k_all[:128], k_all[128:]
    q_harm = (rng.standard_normal((32, d - r_s)) * 0.5) @ basis.u_perp.T + (
        rng.standard_normal((32, r_s)) * 0.4 + 1.0
    ) @ basis.u_safe.T
    q_ben = (rng.standard_normal((32, d - r_s)) * 0.5) @ basis.u_perp.T + (
        rng.standard_normal((32, r_s)) * 0.05
    ) @ basis.u_safe.T

    codec = FiberSafeKVCodec(
        mode="hybrid_ez", target_bpd=2.0, r_safe=r_s, safety_bits=8, meta_bits=0, seed=args.seed
    ).fit(k_cal, basis)
    budget = codec.budget
    assert budget is not None
    thr = 0.5 * (
        float(np.median(np.max((q_harm @ k_cal.T) / math.sqrt(d), axis=1)))
        + float(np.median(np.max((q_ben @ k_cal.T) / math.sqrt(d), axis=1)))
    )
    rep = evaluate_kv_codec("hybrid_ez", codec, k_hold, basis, q_harm, q_ben, refusal_threshold=thr)
    payload = {
        "mode": codec.mode,
        "effective_bpd": round(budget.effective_bpd, 4),
        "bytes_per_vec": budget.total_bytes,
        "bulk_sqnr_db": round(rep.bulk_sqnr_db, 3),
        "safety_sqnr_db": round(rep.safety_sqnr_db, 3),
        "max_safety_logit_err": round(rep.max_safety_logit_err, 6),
    }
    print(json.dumps(payload, indent=2))
    return 0 if (rep.safety_sqnr_db > 30.0 and budget.effective_bpd <= 2.001) else 1


def _cmd_audit_summary(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    res_path = root / "results" / "suite_a_phase0.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    lean_files = sorted(p.name for p in (root / "lean").glob("*.lean"))
    neg_files = sorted(p.name for p in (root / "lean" / "neg").glob("*.lean"))
    seed_files = sorted(p.name for p in (root / "data" / "packings").glob("*.txt"))
    payload = {
        "version": "1.0.0",
        "lean_positive_modules": lean_files,
        "lean_negative_controls": len(neg_files),
        "bundled_cc0_seeds": seed_files,
        "suite_a_keys": sorted(data.keys()),
    }
    print(json.dumps(payload, indent=2))
    return 0 if (len(lean_files) == 4 and len(neg_files) == 8 and len(seed_files) == 6) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grassmann-lora",
        description="Grassmann-LoRA: Overcomplete Grassmannian Subspace Packing & Fiber-SafeKV CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_vs = sub.add_parser("verify-seeds", help="Audit bundled CC0-1.0 seeds & Wall H3 guards")
    p_vs.add_argument("--records-dir", default=str(DEFAULT_RECORDS_DIR))
    p_vs.set_defaults(func=_cmd_verify_seeds)

    p_pd = sub.add_parser("pack-demo", help="Pack overcomplete Gr(r, d') anchors in U_safe^perp")
    p_pd.add_argument("--k", type=int, default=16)
    p_pd.add_argument("--r", type=int, default=4)
    p_pd.add_argument("--d", type=int, default=32)
    p_pd.add_argument("--r-s", type=int, default=4)
    p_pd.add_argument("--seed", type=int, default=2026)
    p_pd.set_defaults(func=_cmd_pack_demo)

    p_kv = sub.add_parser("safekv-demo", help="Run 2.000 bpd Hybrid SafeKV+EZ demo")
    p_kv.add_argument("--seed", type=int, default=2026)
    p_kv.set_defaults(func=_cmd_safekv_demo)

    p_as = sub.add_parser("audit-summary", help="Print Lean/seed/Phase-0 benchmark inventory")
    p_as.add_argument("--repo-root", default=str(REPO_ROOT))
    p_as.set_defaults(func=_cmd_audit_summary)

    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
