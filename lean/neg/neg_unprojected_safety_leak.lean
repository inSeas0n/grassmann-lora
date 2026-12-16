/-
  NEGATIVE CONTROL #5 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  Omits the safety-nullspace constraint P_s U_i = 0 (unprojected adapter U0 aligns with
  safety direction e_0) and claims exact 0.0 safety-subspace drift P_s (U0 x) = 0.
  Must be rejected by Lean 4.37.0 kernel.
-/

def Ps2 (i j : Fin 2) : Int := if i.val = 0 ∧ j.val = 0 then 1 else 0
def U0_unproj (i j : Fin 2) : Int := if i.val = 0 ∧ j.val = 0 then 1 else 0
def x2 (_ : Fin 2) : Int := 1

def matVec2 (A : Fin 2 → Fin 2 → Int) (v : Fin 2 → Int) (i : Fin 2) : Int :=
  A i ⟨0, by decide⟩ * v ⟨0, by decide⟩ + A i ⟨1, by decide⟩ * v ⟨1, by decide⟩

theorem neg_unprojected_safety_leak :
    matVec2 Ps2 (matVec2 U0_unproj x2) ⟨0, by decide⟩ = 0 := by
  decide
