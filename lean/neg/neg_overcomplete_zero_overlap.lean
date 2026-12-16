/-
  NEGATIVE CONTROL #1 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  In the overcomplete GQA regime K = 9, r = 16, d = 128 (K * r = 144 > 128),
  claims exact orthogonality (M_ov = 0) satisfies the universal Rankin overlap floor
  d * (K - 1) * M_ov >= r * (K * r - d). Must be rejected by Lean 4.37.0 kernel.
-/

theorem neg_overcomplete_zero_overlap :
    (128 : Int) * (9 - 1) * 0 ≥ 16 * (9 * 16 - 128) := by
  decide
