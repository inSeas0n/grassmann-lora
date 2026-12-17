import GrassmannLora

/-!
# The Theorems of Grassmann-LoRA, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how core predicates and operators used by the main
  theorems unfold into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `Fin`, `List`).
- Each theorem `example` restates all four core paper theorem families (`T1`–`T4`, 27 audited
  theorems spanning Kronecker-lift invariance, universal Rankin bounds, the `2*r > d` spectral
  wall, the pure-`Nat` `Gr(2, 16)` `N = 49` lifted GQA witness, chordal triangle inequality &
  `GTR-Grassmann` post-training separation/cross-talk ceilings, exact `0.0` multi-LoRA
  safety-nullspace leakage, Pythagorean zero-cross-leakage `Fiber-SafeKV`, reduced-dimension
  Rankin guard, universal + `3x3` rational Cayley orthogonality, and metadata-inclusive exact
  `2.000 bpd` KV byte accounting) with their full unabbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem depends strictly on a
  subset of `{propext, Quot.sound}` (`0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

namespace GrassmannLora.Challenge

/-! ## Theorem Family T1: Kronecker-Lift Invariance, Rankin Bound, Wall H3 & `Gr(2, 16)` Witness -/

section T1
open GrassmannLora.T1

/-! ### T1 Definitional Unfolding Checks -/

example (f : Fin 0 → Int) : finSum 0 f = 0 := rfl

example (n : Nat) (f : Fin (n + 1) → Int) :
    finSum (n + 1) f = finSum n (fun i => f i.castSucc) + f (Fin.last n) := rfl

example {m k n : Nat} (A : Mat m k) (B : Mat k n) (i : Fin m) (j : Fin n) :
    matMul A B i j = finSum k (fun t => A i t * B t j) := rfl

example {m n : Nat} (A : Mat m n) (j : Fin n) (i : Fin m) :
    matT A j i = A i j := rfl

example (d : Nat) (i j : Fin d) :
    matId d i j = (if i = j then 1 else 0) := rfl

example {d : Nat} (A : Mat d d) :
    matTrace A = finSum d (fun i => A i i) := rfl

example {m n : Nat} (A B : Mat m n) :
    frobInner A B = finSum m (fun i => finSum n (fun j => A i j * B i j)) := rfl

example {m n : Nat} (A : Mat m n) :
    frobNormSq A = frobInner A A := rfl

example {d : Nat} (u v : Vec d) :
    vecDot u v = finSum d (fun i => u i * v i) := rfl

example {d : Nat} (u : Vec d) :
    vecNormSq u = vecDot u u := rfl

example {m n : Nat} (A : Mat m n) (x : Vec n) (i : Fin m) :
    matVec A x i = finSum n (fun j => A i j * x j) := rfl

example {m n : Nat} (b : Nat) (A : Mat m n) (i : Fin m) (p : Fin b) (j : Fin n) (q : Fin b) :
    kronId b A ⟨i, p⟩ ⟨j, q⟩ = (if p = q then A i j else 0) := rfl

example {m n b : Nat} (M : BlockMat m n b) (u : Fin n × Fin b) (v : Fin m × Fin b) :
    blockMatT M u v = M v u := rfl

example {m k n b : Nat} (A : BlockMat m k b) (B : BlockMat k n b) (u : Fin m × Fin b) (v : Fin n × Fin b) :
    blockMatMul A B u v = finSum k (fun t => finSum b (fun s => A u ⟨t, s⟩ * B ⟨t, s⟩ v)) := rfl

example {d b : Nat} (M : BlockMat d d b) :
    blockTrace M = finSum d (fun i => finSum b (fun p => M ⟨i, p⟩ ⟨i, p⟩)) := rfl

example {m n b : Nat} (A B : BlockMat m n b) :
    blockFrobInner A B =
      finSum m (fun i => finSum b (fun p => finSum n (fun j => finSum b (fun q => A ⟨i, p⟩ ⟨j, q⟩ * B ⟨i, p⟩ ⟨j, q⟩)))) := rfl

example {m n b : Nat} (M : BlockMat m n b) (x : (Fin n × Fin b) → Int) (u : Fin m × Fin b) :
    blockMatVec M x u = finSum n (fun j => finSum b (fun q => M u ⟨j, q⟩ * x ⟨j, q⟩)) := rfl

example {n b : Nat} (x : (Fin n × Fin b) → Int) :
    blockVecNormSq x = finSum n (fun j => finSum b (fun q => x ⟨j, q⟩ * x ⟨j, q⟩)) := rfl

example : certScale = 1000000000 := rfl
example : certP = 213542024315 := rfl
example : certQ = 1000000000000 := rfl
example : numOff = 120 := rfl

example (p q : ShiftedProj) :
    projOverlapInt p q =
      (dotNat p.diag q.diag : Int) + 2 * dotOffInt (p.det : Int) (q.det : Int) p.off q.off := rfl

/-! ### T1 Headline Theorem Restatements -/

example {m0 r0 : Nat} (b : Nat) (D : Int)
    (P1 P2 : ScaledProj m0 D (r0 : Int))
    (U1 U2 : Mat m0 r0) :
    blockMatT (kronId b P1.M) = kronId b P1.M ∧
    blockMatMul (kronId b P1.M) (kronId b P1.M) = (fun u v => D * kronId b P1.M u v) ∧
    blockTrace (kronId b P1.M) = D * ((b : Int) * (r0 : Int)) ∧
    (r0 : Int) * (D * D * ((b : Int) * (r0 : Int)) - blockFrobInner (kronId b P1.M) (kronId b P2.M)) =
      ((b : Int) * (r0 : Int)) * (D * D * (r0 : Int) - frobInner P1.M P2.M) ∧
    blockMatMul (blockMatT (kronId b U1)) (kronId b U2) = kronId b (matMul (matT U1) U2) ∧
    (∀ (sigSq : Int),
      (∀ v : Vec r0, vecNormSq (matVec (matMul (matT U1) U2) v) ≤ sigSq * vecNormSq v) →
      ∀ w : (Fin r0 × Fin b) → Int,
        blockVecNormSq (blockMatVec (kronId b (matMul (matT U1) U2)) w) ≤ sigSq * blockVecNormSq w) :=
  kronecker_projector_invariance b D P1 P2 U1 U2

example {d K : Nat} (D r : Int)
    (hD : 0 < D) (hd : 1 ≤ d) (hK : 2 ≤ K)
    (P : Fin K → ScaledProj d D r)
    (M_ov : Int)
    (hbound : ∀ (a b : Fin K), a ≠ b → frobInner (P a).M (P b).M ≤ M_ov) :
    (d : Int) * ((K : Int) - 1) * M_ov ≥ D * D * r * ((K : Int) * r - (d : Int)) :=
  overcomplete_interference_floor D r hD hd hK P M_ov hbound

example {d K : Nat} (D r : Int)
    (hD : 0 < D) (hd : 1 ≤ d) (hK : 2 ≤ K) (hr : 0 < r)
    (hover : (d : Int) < (K : Int) * r)
    (P : Fin K → ScaledProj d D r)
    (M_ov : Int)
    (hbound : ∀ (a b : Fin K), a ≠ b → frobInner (P a).M (P b).M ≤ M_ov) :
    0 < M_ov :=
  overcomplete_forbids_zero_overlap D r hD hd hK hr hover P M_ov hbound

example {d K : Nat} (D r : Int)
    (hD : 0 < D) (hd : 1 ≤ d) (hK : 2 ≤ K)
    (P : Fin K → ScaledProj d D r)
    (dmin_sq : Int)
    (hsep : ∀ (a b : Fin K), a ≠ b → dmin_sq ≤ D * D * r - frobInner (P a).M (P b).M) :
    (d : Int) * ((K : Int) - 1) * dmin_sq ≤ D * D * (K : Int) * r * ((d : Int) - r) :=
  rankin_simplex_upper_bound D r hD hd hK P dmin_sq hsep

example (m n : Nat) (hlt : m < n) (A : Mat m n) :
    ∃ x : Vec n, (∃ j : Fin n, x j ≠ 0) ∧ (∀ i : Fin m, finSum n (fun j => A i j * x j) = 0) :=
  homogeneous_underdetermined_nontrivial m n hlt A

example {d r : Nat} (hwall : d < r + r)
    (D1 D2 : Int) (hD1 : 0 < D1) (hD2 : 0 < D2)
    (U1 U2 : Mat d r)
    (hU1 : ∀ a b : Fin r, matMul (matT U1) U1 a b = D1 * matId r a b)
    (hU2 : ∀ a b : Fin r, matMul (matT U2) U2 a b = D2 * matId r a b) :
    ∃ (b : Vec r), 0 < vecNormSq b ∧
      vecNormSq (matVec (matMul (matT U1) U2) b) = D1 * D2 * vecNormSq b :=
  dim_intersection_spectral_wall hwall D1 D2 hD1 hD2 U1 U2 hU1 hU2

example : ¬ ((128 : Int) * (9 - 1) * 0 ≥ 16 * (9 * 16 - 128)) :=
  overcomplete_zero_overlap_false

example : ¬ ((16 : Int) * 48 * 180 ≤ 100 * 49 * 2 * (16 - 2)) :=
  rankin_ceiling_violated_false

example :
    let U1 : Mat 3 2 := fun i j =>
      match i.val, j.val with | 0, 0 => 1 | 1, 1 => 1 | _, _ => 0
    let U2 : Mat 3 2 := fun i j =>
      match i.val, j.val with | 2, 0 => 1 | 1, 1 => 1 | _, _ => 0
    let b : Vec 2 := fun j => if j.val = 1 then 1 else 0
    vecNormSq (matVec (matMul (matT U1) U2) b) = vecNormSq b ∧ 0 < vecNormSq b :=
  dim_intersection_sub1_spec_false

example : ¬ ((8 : Int) * 1 = 1) :=
  kronecker_unscaled_chordal_false

example :
    witnessFrames.length = 49 ∧
    witnessProjs.length = 49 ∧
    (certP * 100000000 < 4622 * 4622 * certQ) ∧
    (∀ (i j : Nat) (hij : i < j) (hj : j < witnessProjs.length),
      let pi := listAt witnessProjs i (Nat.lt_trans hij hj)
      let pj := listAt witnessProjs j hj
      (certQ : Int) * projOverlapInt pi pj < (certP : Int) * (pi.det : Int) * (pj.det : Int) ∧
      (certQ : Int) * (8 * projOverlapInt pi pj) < (8 * (certP : Int)) * (pi.det : Int) * (pj.det : Int)) :=
  lifted_gr2_16_n49_witness

end T1

/-! ## Theorem Family T2: Chordal Metric Triangle Inequality & `GTR-Grassmann` Separation -/

section T2
open GrassmannLora.T2

/-! ### T2 Definitional Unfolding Checks -/

example {m n : Nat} (A B : Mat m n) (i : Fin m) (j : Fin n) :
    matAdd A B i j = A i j + B i j := rfl

example {m n : Nat} (A B : Mat m n) (i : Fin m) (j : Fin n) :
    matSub A B i j = A i j - B i j := rfl

example {m n : Nat} (c : Int) (A : Mat m n) (i : Fin m) (j : Fin n) :
    matScale c A i j = c * A i j := rfl

example {m n : Nat} (A B : Mat m n) :
    frobInner A B = finSum m (fun i => finSum n (fun j => A i j * B i j)) := rfl

example {m n : Nat} (A : Mat m n) :
    frobNormSq A = frobInner A A := rfl

/-! ### T2 Headline Theorem Restatements -/

example {d : Nat} (P Q R : Mat d d) (a b : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hPQ : frobNormSq (matSub P Q) ≤ 2 * (a * a))
    (hQR : frobNormSq (matSub Q R) ≤ 2 * (b * b)) :
    frobNormSq (matSub P R) ≤ 2 * ((a + b) * (a + b)) :=
  chordal_triangle_inequality P Q R a b ha hb hPQ hQR

example {d : Nat}
    (Pbar_i Pbar_j P_i P_j : Mat d d) (dmin tau : Int)
    (htau : 0 ≤ tau) (hgap : 2 * tau < dmin)
    (hanchor : 2 * (dmin * dmin) ≤ frobNormSq (matSub Pbar_i Pbar_j))
    (htr_i : frobNormSq (matSub P_i Pbar_i) ≤ 2 * (tau * tau))
    (htr_j : frobNormSq (matSub P_j Pbar_j) ≤ 2 * (tau * tau)) :
    2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) ≤ frobNormSq (matSub P_i P_j) ∧
    0 < 2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) :=
  gtr_post_training_separation Pbar_i Pbar_j P_i P_j dmin tau htau hgap hanchor htr_i htr_j

example {d n : Nat} {D r : Int}
    (hD : 0 < D)
    (Pbar_i Pbar_j : Mat d d)
    (Pi Pj : ScaledProj d D r)
    (dmin tau : Int) (htau : 0 ≤ tau) (hgap : 2 * tau < dmin)
    (hanchor : 2 * (dmin * dmin) ≤ frobNormSq (matSub Pbar_i Pbar_j))
    (htr_i : frobNormSq (matSub Pi.M Pbar_i) ≤ 2 * (tau * tau))
    (htr_j : frobNormSq (matSub Pj.M Pbar_j) ≤ 2 * (tau * tau))
    (Ai Aj : Mat d n)
    (hspan_i : matMul Pi.M Ai = matScale D Ai)
    (hspan_j : matMul Pj.M Aj = matScale D Aj) :
    frobInner Pi.M Pj.M ≤ D * D * r - (dmin - 2 * tau) * (dmin - 2 * tau) ∧
    (D * D) * (frobInner Ai Aj * frobInner Ai Aj) ≤
      (D * D * r - (dmin - 2 * tau) * (dmin - 2 * tau)) * frobNormSq Ai * frobNormSq Aj :=
  gtr_merged_crosstalk_ceiling hD Pbar_i Pbar_j Pi Pj dmin tau htau hgap hanchor htr_i htr_j Ai Aj hspan_i hspan_j

example :
    ¬ (∀ dmin tau : Int, 0 < dmin → 2 * tau ≥ dmin → 0 < dmin - 2 * tau) :=
  gtr_boundary_collision_counterexample

end T2

/-! ## Theorem Family T3: Safety-Nullspace Leakage, `Fiber-SafeKV` & Reduced-Dimension Rankin -/

section T3
open GrassmannLora.T3

/-! ### T3 Definitional Unfolding Checks -/

example {d : Nat} (u v : Vec d) (i : Fin d) :
    vecAdd u v i = u i + v i := rfl

example {d : Nat} (c : Int) (u : Vec d) (i : Fin d) :
    vecScale c u i = c * u i := rfl

example {d : Nat} (u v : Vec d) :
    vecDot u v = finSum d (fun i => u i * v i) := rfl

example {d : Nat} (u : Vec d) :
    vecNormSq u = vecDot u u := rfl

example {K d r din : Nat}
    (alpha : Fin K → Int) (U : Fin K → Mat d r) (S : Fin K → Mat r r) (Vt : Fin K → Mat r din)
    (x : Vec din) (i : Fin d) :
    mergedLoraOut alpha U S Vt x i =
      finSum K (fun t => alpha t * matVec (matMul (U t) (matMul (S t) (Vt t))) x i) := rfl

/-! ### T3 Headline Theorem Restatements -/

example {K d r din : Nat}
    (Ps : Mat d d)
    (alpha : Fin K → Int)
    (U : Fin K → Mat d r)
    (S : Fin K → Mat r r)
    (Vt : Fin K → Mat r din)
    (x : Vec din)
    (hnull : ∀ (t : Fin K) (i : Fin d) (j : Fin r), matMul Ps (U t) i j = 0) :
    ∀ i : Fin d, matVec Ps (mergedLoraOut alpha U S Vt x) i = 0 :=
  lora_safety_zero_leakage Ps alpha U S Vt x hnull

example {d : Nat} (D : Int) (hD : 0 < D)
    (Ps Pperp : Mat d d)
    (hPs_sym : ∀ i j, Ps i j = Ps j i)
    (hPp_sym : ∀ i j, Pperp i j = Pperp j i)
    (hcomp : ∀ i j, Ps i j + Pperp i j = D * matId d i j)
    (horth : ∀ i j, matMul Ps Pperp i j = 0)
    (dk qs : Vec d)
    (hqs_safe : ∀ i, matVec Ps qs i = D * qs i)
    (eps_s : Int)
    (hsafe_err : vecNormSq (matVec Ps dk) ≤ (D * D) * (eps_s * eps_s)) :
    (D * D) * vecNormSq dk = vecNormSq (matVec Ps dk) + vecNormSq (matVec Pperp dk) ∧
    D * vecDot qs dk = vecDot qs (matVec Ps dk) ∧
    vecDot qs dk * vecDot qs dk ≤ vecNormSq qs * (eps_s * eps_s) :=
  fibered_kv_pythagorean_zero_cross_leak D hD Ps Pperp hPs_sym hPp_sym hcomp horth dk qs hqs_safe eps_s hsafe_err

example {d K : Nat} (D r rs : Int)
    (hD : 0 < D) (hK : 2 ≤ K) (hr : 0 ≤ r) (hd' : 0 < (d : Int) - rs)
    (Pperp : ScaledProj d D ((d : Int) - rs))
    (P : Fin K → ScaledProj d D r)
    (hcontain : ∀ (t : Fin K) (i j : Fin d), matMul Pperp.M (P t).M i j = D * (P t).M i j)
    (M_ov : Int)
    (hbound : ∀ (a b : Fin K), a ≠ b → frobInner (P a).M (P b).M ≤ M_ov) :
    ((d : Int) - rs) * ((K : Int) - 1) * M_ov ≥ D * D * r * ((K : Int) * r - ((d : Int) - rs)) ∧
    ∀ dmin_sq : Int,
      (∀ (a b : Fin K), a ≠ b → dmin_sq ≤ D * D * r - frobInner (P a).M (P b).M) →
      ((d : Int) - rs) * ((K : Int) - 1) * dmin_sq ≤ D * D * (K : Int) * r * (((d : Int) - rs) - r) :=
  fibered_rankin_reduced_dim D r rs hD hK hr hd' Pperp P hcontain M_ov hbound

example :
    ∃ (Ps U : Mat 2 2) (x : Vec 2),
      matVec Ps (matVec U x) ⟨0, by decide⟩ ≠ 0 :=
  unprojected_lora_leaks_safety

example : (1 + 25) * (1 + 25) > (20 * 1) * (20 * 1) :=
  nonorth_kv_cross_leak_blowup

end T3

/-! ## Theorem Family T4: Rational Cayley Orthogonality & Exact KV Byte Accounting -/

section T4
open GrassmannLora.T4

/-! ### T4 Definitional Unfolding Checks -/

example (n : Nat) (i j : Fin n) :
    matId n i j = (if i = j then 1 else 0) := rfl

example {m n : Nat} (A : Mat m n) (j : Fin n) (i : Fin m) :
    matT A j i = A i j := rfl

example (d rs bhi blo metaBits : Nat) :
    kvTotalBits d rs bhi blo metaBits = rs * bhi + (d - rs) * blo + metaBits := rfl

example (d rs bhi blo metaBits : Nat) :
    kvTotalBytes d rs bhi blo metaBits = (kvTotalBits d rs bhi blo metaBits + 7) / 8 := rfl

/-! ### T4 Headline Theorem Restatements -/

example {n : Nat} (A N : Mat n n) (delta : Int)
    (hskew : ∀ i j, A j i = -A i j)
    (hMN : matMul (matAdd (matId n) A) N = matScale delta (matId n))
    (hNM : matMul N (matAdd (matId n) A) = matScale delta (matId n)) :
    let Q := matMul (matSub (matId n) A) N
    matMul (matT Q) Q = matScale (delta * delta) (matId n) ∧
    matMul Q (matT Q) = matScale (delta * delta) (matId n) :=
  cayley_exact_orthogonality A N delta hskew hMN hNM

example (a b c : Int) :
    let A := skew3 a b c
    let N := adjIdPlusSkew3 a b c
    let delta := 1 + a * a + b * b + c * c
    let Q := matMul (matSub (matId 3) A) N
    0 < delta ∧
    matMul (matT Q) Q = matScale (delta * delta) (matId 3) ∧
    matMul Q (matT Q) = matScale (delta * delta) (matId 3) :=
  cayley_3x3_nonsingular_and_orthogonal a b c

example (d rs1 rs2 bhi1 bhi2 blo1 blo2 meta1 meta2 : Nat)
    (hrs1 : rs1 ≤ d) (hrs2 : rs2 ≤ d)
    (hrs : rs1 ≤ rs2) (hbhi : bhi1 ≤ bhi2) (hblo : blo1 ≤ blo2)
    (hmeta : meta1 ≤ meta2) (hord : blo2 ≤ bhi2) :
    kvTotalBits d rs1 bhi1 blo1 meta1 ≤ kvTotalBits d rs2 bhi2 blo2 meta2 ∧
    kvTotalBytes d rs1 bhi1 blo1 meta1 ≤ kvTotalBytes d rs2 bhi2 blo2 meta2 :=
  byte_exact_kv_bitrate_monotone d rs1 rs2 bhi1 bhi2 blo1 blo2 meta1 meta2 hrs1 hrs2 hrs hbhi hblo hmeta hord

example (d rs bhi blo metaBits : Nat)
    (hrs_pos : 1 ≤ rs) (hrs_le : rs ≤ d) (hhi : blo < bhi) :
    d * blo < kvTotalBits d rs bhi blo metaBits :=
  kv_bitrate_strict_above_lo d rs bhi blo metaBits hrs_pos hrs_le hhi

example (d rs bhi blo metaBits : Nat) :
    kvTotalBits d rs bhi blo metaBits ≤ 8 * kvTotalBytes d rs bhi blo metaBits ∧
    8 * kvTotalBytes d rs bhi blo metaBits < kvTotalBits d rs bhi blo metaBits + 8 :=
  kv_byte_ceiling_exact d rs bhi blo metaBits

example :
    4 + 16 + 68 + 40 = 128 ∧
    4 * 8 + 16 * 3 + 68 * 2 + 40 * 1 = 128 * 2 ∧
    4 + 16 + 52 + 56 = 128 ∧
    4 * 8 + 16 * 3 + 52 * 2 + 56 * 1 + 16 = 128 * 2 :=
  hybrid_safekv_ez_exact_2bpd

example : ¬ (kvTotalBits 128 4 8 2 0 ≤ 128 * 2) :=
  free_safety_fiber_bits_false

end T4

/-! ## Strict Constructive Axiom Pinning (`⊆ {propext, Quot.sound}`, `0 Classical.choice`) -/

/-- info: 'GrassmannLora.T1.kronecker_projector_invariance' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.kronecker_projector_invariance

/-- info: 'GrassmannLora.T1.overcomplete_interference_floor' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.overcomplete_interference_floor

/-- info: 'GrassmannLora.T1.overcomplete_forbids_zero_overlap' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.overcomplete_forbids_zero_overlap

/-- info: 'GrassmannLora.T1.rankin_simplex_upper_bound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.rankin_simplex_upper_bound

/-- info: 'GrassmannLora.T1.homogeneous_underdetermined_nontrivial' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.homogeneous_underdetermined_nontrivial

/-- info: 'GrassmannLora.T1.dim_intersection_spectral_wall' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.dim_intersection_spectral_wall

/-- info: 'GrassmannLora.T1.overcomplete_zero_overlap_false' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.overcomplete_zero_overlap_false

/-- info: 'GrassmannLora.T1.rankin_ceiling_violated_false' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.rankin_ceiling_violated_false

/-- info: 'GrassmannLora.T1.dim_intersection_sub1_spec_false' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.dim_intersection_sub1_spec_false

/-- info: 'GrassmannLora.T1.kronecker_unscaled_chordal_false' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.kronecker_unscaled_chordal_false

/-- info: 'GrassmannLora.T1.lifted_gr2_16_n49_witness' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T1.lifted_gr2_16_n49_witness

/-- info: 'GrassmannLora.T2.chordal_triangle_inequality' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T2.chordal_triangle_inequality

/-- info: 'GrassmannLora.T2.gtr_post_training_separation' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T2.gtr_post_training_separation

/-- info: 'GrassmannLora.T2.gtr_merged_crosstalk_ceiling' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T2.gtr_merged_crosstalk_ceiling

/-- info: 'GrassmannLora.T2.gtr_boundary_collision_counterexample' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T2.gtr_boundary_collision_counterexample

/-- info: 'GrassmannLora.T3.lora_safety_zero_leakage' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T3.lora_safety_zero_leakage

/-- info: 'GrassmannLora.T3.fibered_kv_pythagorean_zero_cross_leak' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T3.fibered_kv_pythagorean_zero_cross_leak

/-- info: 'GrassmannLora.T3.fibered_rankin_reduced_dim' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T3.fibered_rankin_reduced_dim

/-- info: 'GrassmannLora.T3.unprojected_lora_leaks_safety' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T3.unprojected_lora_leaks_safety

/-- info: 'GrassmannLora.T3.nonorth_kv_cross_leak_blowup' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T3.nonorth_kv_cross_leak_blowup

/-- info: 'GrassmannLora.T4.cayley_exact_orthogonality' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T4.cayley_exact_orthogonality

/-- info: 'GrassmannLora.T4.cayley_3x3_nonsingular_and_orthogonal' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T4.cayley_3x3_nonsingular_and_orthogonal

/-- info: 'GrassmannLora.T4.byte_exact_kv_bitrate_monotone' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T4.byte_exact_kv_bitrate_monotone

/-- info: 'GrassmannLora.T4.kv_bitrate_strict_above_lo' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T4.kv_bitrate_strict_above_lo

/-- info: 'GrassmannLora.T4.kv_byte_ceiling_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T4.kv_byte_ceiling_exact

/-- info: 'GrassmannLora.T4.hybrid_safekv_ez_exact_2bpd' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T4.hybrid_safekv_ez_exact_2bpd

/-- info: 'GrassmannLora.T4.free_safety_fiber_bits_false' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms GrassmannLora.T4.free_safety_fiber_bits_false

end GrassmannLora.Challenge
