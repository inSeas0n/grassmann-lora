/-
  NEGATIVE CONTROL #2 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  Claims squared chordal distance d_c^2 = 180 / 100 = 1.80 on Gr(2, 16) with N = 49
  satisfies the Conway-Hardin-Sloane / Rankin simplex ceiling 343 / 192 ~= 1.786458.
  Must be rejected by Lean 4.37.0 kernel.
-/

theorem neg_rankin_ceiling_violated :
    (16 : Int) * (49 - 1) * 180 ≤ 100 * 49 * 2 * (16 - 2) := by
  decide
