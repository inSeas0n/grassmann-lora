/-
  NEGATIVE CONTROL #6 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  Under a non-orthogonal safety/residual split with cos(theta) = 1/4, eps_s = 1/100, and
  coarse residual error eps_perp = 1 (scaled by 100: eps_s = 1, leak = 25, total = 26),
  claims zero eps_perp leakage (|q_s^T dk| <= eps_s). Must be rejected by Lean 4.37.0 kernel.
-/

theorem neg_kv_cross_leak_nonorth :
    let eps_s_scaled : Int := 1
    let eps_perp_leak_scaled : Int := 25
    let total_err : Int := eps_s_scaled + eps_perp_leak_scaled
    total_err * total_err ≤ eps_s_scaled * eps_s_scaled := by
  decide
