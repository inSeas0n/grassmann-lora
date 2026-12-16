/-
  NEGATIVE CONTROL #8 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  Conflates raw squared chordal distance d_c^2 with normalized (1/r) d_c^2 under an
  8x Kronecker lift (b = 8), falsely claiming raw d_c^2(P1 ⊗ I_8, P2 ⊗ I_8) = d_c^2(P1, P2)
  for distinct orthogonal projectors (d_c^2(P1, P2) = 1786457975685 / 10^12 > 0).
  Must be rejected by Lean 4.37.0 kernel.
-/

theorem neg_kronecker_unscaled_chordal :
    let b : Nat := 8
    let dc2_base_num : Nat := 1786457975685
    b * dc2_base_num = dc2_base_num := by
  decide
