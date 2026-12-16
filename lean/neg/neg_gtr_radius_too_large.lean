/-
  NEGATIVE CONTROL #4 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  At trust-region radius tau = d_min / 2 (here d_min = 10, tau = 5, violating 2*tau < d_min),
  claims strictly positive GTR post-training separation d_min - 2 * tau > 0.
  Must be rejected by Lean 4.37.0 kernel.
-/

theorem neg_gtr_radius_too_large :
    let dmin : Int := 10
    let tau : Int := 5
    2 * tau ≥ dmin ∧ (0 : Int) < dmin - 2 * tau := by
  decide
