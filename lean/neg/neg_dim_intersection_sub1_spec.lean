/-
  NEGATIVE CONTROL #3 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  In Gr(2, 3) where 2 * r = 4 > 3 = d (Wall H3), claims two orthonormal 2-frames U1, U2
  satisfy strict sub-unit spectral norm ||(U1^T U2) b||_2^2 < ||b||_2^2 on their intersection
  direction b = (0, 1). Must be rejected by Lean 4.37.0 kernel.
-/

def finSum3 (f : Fin 3 → Int) : Int :=
  f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩

def finSum2 (f : Fin 2 → Int) : Int :=
  f ⟨0, by decide⟩ + f ⟨1, by decide⟩

def U1_gr2_3 (i : Fin 3) (j : Fin 2) : Int :=
  match i.val, j.val with | 0, 0 => 1 | 1, 1 => 1 | _, _ => 0

def U2_gr2_3 (i : Fin 3) (j : Fin 2) : Int :=
  match i.val, j.val with | 2, 0 => 1 | 1, 1 => 1 | _, _ => 0

def gramDot (a b : Fin 2) : Int :=
  finSum3 (fun i => U1_gr2_3 i a * U2_gr2_3 i b)

def bWit (j : Fin 2) : Int := if j.val = 1 then 1 else 0

theorem neg_dim_intersection_sub1_spec :
    finSum2 (fun a => (finSum2 (fun b => gramDot a b * bWit b)) * (finSum2 (fun b => gramDot a b * bWit b)))
    < finSum2 (fun j => bWit j * bWit j) := by
  decide
