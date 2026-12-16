/-
  T2: Chordal Metric Triangle Inequality & Geodesic-Trust-Region (GTR-Grassmann)
      Post-Training Separation & Multi-LoRA Cross-Talk Ceiling.
  Pure Init-only Lean 4.37.0 (ZERO Mathlib, ZERO sorryAx, ZERO native_decide,
  ZERO grind, ZERO omega, ZERO Classical.choice; axioms <= {propext, Quot.sound}).
-/

namespace GrassmannLora.T2

-- ============================================================================
-- 1. Pure-Init Finite Sums, Matrices & Core Integer Arithmetic (Zero Choice)
-- ============================================================================

def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f (Fin.last n)

abbrev Mat (m n : Nat) := Fin m → Fin n → Int

def matAdd {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j + B i j

def matSub {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j - B i j

def matScale {m n : Nat} (c : Int) (A : Mat m n) : Mat m n :=
  fun i j => c * A i j

def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun t => A i t * B t j)

def matTrace {d : Nat} (A : Mat d d) : Int :=
  finSum d (fun i => A i i)

def frobInner {m n : Nat} (A B : Mat m n) : Int :=
  finSum m (fun i => finSum n (fun j => A i j * B i j))

def frobNormSq {m n : Nat} (A : Mat m n) : Int :=
  frobInner A A

/-- Orthogonal projector scaled by integer denominator D > 0:
    P_tilde = D * P, satisfying symmetry, P_tilde^2 = D * P_tilde, tr(P_tilde) = D * r. -/
structure ScaledProj (d : Nat) (D r : Int) where
  M : Mat d d
  symm : ∀ i j, M i j = M j i
  idem : ∀ i j, matMul M M i j = D * M i j
  trace_eq : matTrace M = D * r

-- ============================================================================
-- 2. Elementary Integer & finSum Lemmas (Zero omega, Zero Classical.choice)
-- ============================================================================

private theorem int_add_neg (x : Int) : x + -x = 0 := by
  rw [← Int.sub_eq_add_neg, Int.sub_self]

private theorem int_neg_add (x : Int) : -x + x = 0 := by
  rw [Int.add_comm, int_add_neg]

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat k => exact Int.natCast_nonneg (k * k)
  | negSucc k =>
    have h : Int.negSucc k * Int.negSucc k = ((k + 1) * (k + 1) : Nat) := by
      simp [Int.negSucc_mul_negSucc]
    rw [h]
    exact Int.natCast_nonneg ((k + 1) * (k + 1))

private theorem int_le_of_mul_le_mul_left_pos {c a b : Int} (hc : 0 < c) (h : c * a ≤ c * b) :
    a ≤ b := by
  cases Int.decLe a b with
  | isTrue hab => exact hab
  | isFalse hnot =>
    have hlt : b < a := Int.lt_of_not_ge hnot
    have hsub : 0 < a - b := Int.sub_pos.mpr hlt
    have hpos : 0 < c * (a - b) := Int.mul_pos hc hsub
    rw [Int.mul_sub] at hpos
    have hgt : c * b < c * a := Int.sub_pos.mp hpos
    exact False.elim ((Int.not_le.mpr hgt) h)

private theorem int_eq_zero_of_sq_le_zero {x : Int} (h : x * x ≤ 0) : x = 0 := by
  cases x with
  | ofNat k =>
    cases k with
    | zero => rfl
    | succ m =>
      have hp : (0 : Int) < Int.ofNat (m + 1) * Int.ofNat (m + 1) :=
        Int.mul_pos (Int.ofNat_lt.mpr (Nat.succ_pos m)) (Int.ofNat_lt.mpr (Nat.succ_pos m))
      exact False.elim ((Int.not_le.mpr hp) h)
  | negSucc k =>
    have hp : (0 : Int) < Int.negSucc k * Int.negSucc k := by
      have heq : Int.negSucc k * Int.negSucc k = Int.ofNat ((k + 1) * (k + 1)) := by
        simp [Int.negSucc_mul_negSucc]
      rw [heq]
      exact Int.ofNat_lt.mpr (Nat.mul_pos (Nat.succ_pos k) (Nat.succ_pos k))
    exact False.elim ((Int.not_le.mpr hp) h)

private theorem int_pos_of_nonneg_of_ne {x : Int} (hnn : 0 ≤ x) (hne : x ≠ 0) : 0 < x := by
  cases x with
  | ofNat k =>
    cases k with
    | zero => exact False.elim (hne rfl)
    | succ m => exact Int.ofNat_lt.mpr (Nat.succ_pos m)
  | negSucc k =>
    have hneg : Int.negSucc k < 0 := Int.negSucc_lt_zero k
    exact False.elim ((Int.not_le.mpr hneg) hnn)

private theorem int_le_of_sq_le_sq_nonneg {a b : Int} (hb : 0 ≤ b) (h : a * a ≤ b * b) :
    a ≤ b := by
  cases Int.decLe a b with
  | isTrue hab => exact hab
  | isFalse hnot =>
    have hba : b < a := Int.lt_of_not_ge hnot
    have h1 : 0 < a - b := Int.sub_pos.mpr hba
    have ha_pos : 0 < a := Int.lt_of_le_of_lt hb hba
    have h2 : 0 < a + b := Int.add_pos_of_pos_of_nonneg ha_pos hb
    have hp : 0 < (a - b) * (a + b) := Int.mul_pos h1 h2
    have hid : (a - b) * (a + b) = a * a - b * b := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]
      simp only [Int.sub_eq_add_neg, Int.neg_add]
      rw [Int.add_assoc (a * a), ← Int.add_assoc (a * b), int_add_neg, Int.zero_add]
    rw [hid] at hp
    have hgt : b * b < a * a := Int.sub_pos.mp hp
    exact False.elim ((Int.not_le.mpr hgt) h)

private theorem int_sq_add (a b : Int) : (a + b) * (a + b) = a * a + b * b + 2 * (a * b) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a, Int.two_mul]
  rw [Int.add_assoc (a * a), Int.add_comm (a * b) (b * b),
      ← Int.add_assoc (a * b) (b * b), Int.add_comm (a * b) (b * b),
      Int.add_assoc (b * b), ← Int.add_assoc (a * a) (b * b)]

private theorem int_sq_sub (a b : Int) : (a - b) * (a - b) = a * a + b * b - 2 * (a * b) := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b a, Int.two_mul]
  simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
  rw [Int.add_assoc (a * a), Int.add_comm (-(a * b)) (b * b),
      ← Int.add_assoc (-(a * b)) (b * b), Int.add_comm (-(a * b)) (b * b),
      Int.add_assoc (b * b), ← Int.add_assoc (a * a) (b * b)]

private theorem int_sq_mul (a b : Int) : (a * b) * (a * b) = (a * a) * (b * b) := by
  rw [Int.mul_assoc, Int.mul_left_comm b a b, ← Int.mul_assoc]

private theorem int_two_sq_mul (a b : Int) :
    (2 * (a * a)) * (2 * (b * b)) = (2 * (a * b)) * (2 * (a * b)) := by
  calc (2 * (a * a)) * (2 * (b * b))
      = (2 * 2) * ((a * a) * (b * b)) := by
        rw [Int.mul_assoc 2, Int.mul_left_comm (a * a) 2, ← Int.mul_assoc]
    _ = (2 * 2) * ((a * b) * (a * b)) := by rw [← int_sq_mul]
    _ = (2 * (a * b)) * (2 * (a * b)) := (int_sq_mul 2 (a * b)).symm

theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem finSum_zero (n : Nat) : finSum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [finSum]; rw [ih, Int.add_zero]

theorem finSum_add (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih, Int.add_assoc, Int.add_left_comm (finSum k (fun i => g i.castSucc)), ← Int.add_assoc]

theorem finSum_sub (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih]
    simp only [Int.sub_eq_add_neg, Int.neg_add]
    rw [Int.add_assoc, Int.add_left_comm (-finSum k (fun i => g i.castSucc)), ← Int.add_assoc]

theorem finSum_const_mul (n : Nat) (c : Int) (f : Fin n → Int) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih => simp only [finSum]; rw [ih, Int.mul_add]

theorem finSum_mul_const (n : Nat) (f : Fin n → Int) (c : Int) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih => simp only [finSum]; rw [ih, Int.add_mul]

theorem finSum_nonneg (n : Nat) (f : Fin n → Int) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ finSum n f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    exact Int.add_nonneg (ih (fun i => f i.castSucc) (fun i => hf i.castSucc)) (hf (Fin.last k))

theorem finSum_le_finSum (n : Nat) (f g : Fin n → Int) (h : ∀ i, f i ≤ g i) :
    finSum n f ≤ finSum n g := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    exact Int.add_le_add (ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)) (h (Fin.last k))

theorem finSum_swap (m n : Nat) (f : Fin m → Fin n → Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero => simp only [finSum]; exact (finSum_zero n).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add n]

-- ============================================================================
-- 3. Exact Cauchy-Schwarz & Frobenius Metric Identities
-- ============================================================================

theorem cauchy_schwarz_step (A B S a b : Int)
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hCS : S * S ≤ A * B) :
    (S + a * b) * (S + a * b) ≤ (A + a * a) * (B + b * b) := by
  cases Int.decEq A 0 with
  | isTrue hA0 =>
    subst hA0
    have hS0 : S = 0 := int_eq_zero_of_sq_le_zero (by simpa [Int.zero_mul] using hCS)
    subst hS0
    simp only [Int.zero_add]
    rw [int_sq_mul, Int.mul_add]
    have hnn : 0 ≤ (a * a) * B := Int.mul_nonneg (int_sq_nonneg a) hB
    have hle := Int.add_le_add_right hnn ((a * a) * (b * b))
    simpa [Int.zero_add] using hle
  | isFalse hAne =>
    have hApos : 0 < A := int_pos_of_nonneg_of_ne hA hAne
    have hterm1 : 0 ≤ (A * b - S * a) * (A * b - S * a) := int_sq_nonneg _
    have hterm2 : 0 ≤ (A + a * a) * (A * B - S * S) :=
      Int.mul_nonneg (Int.add_nonneg hA (int_sq_nonneg a)) (Int.sub_nonneg.mpr hCS)
    have hrhs_nn : 0 ≤ (A * b - S * a) * (A * b - S * a) + (A + a * a) * (A * B - S * S) :=
      Int.add_nonneg hterm1 hterm2
    have hdiff : A * ((A + a * a) * (B + b * b) - (S + a * b) * (S + a * b)) =
        (A * b - S * a) * (A * b - S * a) + (A + a * a) * (A * B - S * S) := by
      have hsub : (A + a * a) * (B + b * b) - (S + a * b) * (S + a * b) =
          (A * B - S * S) + A * (b * b) + (a * a) * B - 2 * (S * (a * b)) := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, int_sq_add, int_sq_mul]
        simp only [Int.sub_eq_add_neg, Int.neg_add]
        -- Put (a*a)*(b*b) next to -(a*a)*(b*b)
        rw [Int.add_assoc (A * B + A * (b * b)),
            Int.add_assoc (a * a * B),
            ← Int.add_assoc (a * a * (b * b)) (-(S * S) + -(a * a * (b * b))),
            Int.add_comm (-(S * S)) (-(a * a * (b * b))),
            ← Int.add_assoc (a * a * (b * b)) (-(a * a * (b * b))),
            int_add_neg, Int.zero_add,
            Int.add_left_comm (a * a * B) (-(S * S)),
            ← Int.add_assoc (A * B + A * (b * b)) (-(S * S)),
            Int.add_assoc (A * B) (A * (b * b)) (-(S * S)),
            Int.add_comm (A * (b * b)) (-(S * S)),
            ← Int.add_assoc (A * B) (-(S * S)),
            ← Int.add_assoc (A * B + -(S * S) + A * (b * b))]
      rw [hsub, Int.mul_sub, Int.mul_add, Int.mul_add]
      rw [int_sq_sub, Int.add_mul, Int.mul_sub (a * a)]
      rw [int_sq_mul A b, int_sq_mul S a, Int.mul_comm (S * S) (a * a)]
      have hcross : A * (2 * (S * (a * b))) = 2 * (A * b * (S * a)) := by
        have hp : A * (S * (a * b)) = A * b * (S * a) := by
          rw [Int.mul_assoc A b (S * a), Int.mul_left_comm b S a, Int.mul_comm b a]
        rw [Int.mul_left_comm A 2, hp]
      have hmid : A * (a * a * B) = a * a * (A * B) :=
        Int.mul_left_comm A (a * a) B
      rw [hcross, hmid]
      simp only [Int.sub_eq_add_neg, Int.mul_assoc A A (b * b)]
      -- Cancel a*a*(S*S) and -(a*a*(S*S)) on RHS
      generalize A * (A * B + -(S * S)) = t1
      generalize A * (A * (b * b)) = t2
      generalize a * a * (A * B) = t3
      generalize 2 * (A * b * (S * a)) = t4
      generalize a * a * (S * S) = t5
      -- Goal: t1 + t2 + t3 + -t4 = t2 + t5 + -t4 + (t1 + (t3 + -t5))
      rw [Int.add_comm t3 (-t5), ← Int.add_assoc t1 (-t5) t3,
          Int.add_comm t1 (-t5), Int.add_assoc (-t5) t1 t3,
          ← Int.add_assoc (t2 + t5 + -t4) (-t5),
          Int.add_assoc (t2 + t5) (-t4) (-t5), Int.add_comm (-t4) (-t5),
          ← Int.add_assoc (t2 + t5) (-t5), Int.add_assoc t2 t5 (-t5),
          int_add_neg, Int.add_zero, Int.add_assoc t2 (-t4),
          Int.add_comm (-t4) (t1 + t3), ← Int.add_assoc t2 (t1 + t3),
          Int.add_comm t1 t3, ← Int.add_assoc t2 t3 t1,
          Int.add_comm (t2 + t3) t1, ← Int.add_assoc t1 t2 t3]
    have hmul_nn : A * 0 ≤ A * ((A + a * a) * (B + b * b) - (S + a * b) * (S + a * b)) := by
      rw [Int.mul_zero, hdiff]; exact hrhs_nn
    exact Int.sub_nonneg.mp (int_le_of_mul_le_mul_left_pos hApos hmul_nn)

theorem cauchy_schwarz_fin (n : Nat) (u v : Fin n → Int) :
    finSum n (fun i => u i * v i) * finSum n (fun i => u i * v i) ≤
    finSum n (fun i => u i * u i) * finSum n (fun i => v i * v i) := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    have hA : 0 ≤ finSum k (fun i => u i.castSucc * u i.castSucc) :=
      finSum_nonneg k _ (fun i => int_sq_nonneg (u i.castSucc))
    have hB : 0 ≤ finSum k (fun i => v i.castSucc * v i.castSucc) :=
      finSum_nonneg k _ (fun i => int_sq_nonneg (v i.castSucc))
    exact cauchy_schwarz_step _ _ _ (u (Fin.last k)) (v (Fin.last k)) hA hB
      (ih (fun i => u i.castSucc) (fun i => v i.castSucc))

theorem frobNormSq_nonneg {m n : Nat} (A : Mat m n) : 0 ≤ frobNormSq A := by
  unfold frobNormSq frobInner
  exact finSum_nonneg m _ (fun i => finSum_nonneg n _ (fun j => int_sq_nonneg (A i j)))

private theorem cauchy_schwarz_pair (A1 B1 S1 A2 B2 S2 : Int)
    (hA1 : 0 ≤ A1) (hB1 : 0 ≤ B1) (hA2 : 0 ≤ A2) (hB2 : 0 ≤ B2)
    (h1 : S1 * S1 ≤ A1 * B1) (h2 : S2 * S2 ≤ A2 * B2) :
    (S1 + S2) * (S1 + S2) ≤ (A1 + A2) * (B1 + B2) := by
  have hcross_sq : (S1 * S2) * (S1 * S2) ≤ (A1 * B2) * (A2 * B1) := by
    have hr : (A1 * B2) * (A2 * B1) = (A1 * B1) * (A2 * B2) := by
      rw [Int.mul_assoc, Int.mul_left_comm B2 A2 B1, Int.mul_comm B2 B1,
          Int.mul_left_comm A2 B1 B2, ← Int.mul_assoc A1 B1]
    rw [int_sq_mul, hr]
    exact Int.le_trans
      (Int.mul_le_mul_of_nonneg_right h1 (int_sq_nonneg S2))
      (Int.mul_le_mul_of_nonneg_left h2 (Int.mul_nonneg hA1 hB1))
  have hcross2 : 2 * (S1 * S2) ≤ A1 * B2 + A2 * B1 := by
    have h4 : (2 * (S1 * S2)) * (2 * (S1 * S2)) ≤ (A1 * B2 + A2 * B1) * (A1 * B2 + A2 * B1) := by
      have hl : (2 * (S1 * S2)) * (2 * (S1 * S2)) = 4 * ((S1 * S2) * (S1 * S2)) := by
        rw [int_sq_mul]; rfl
      have hr : (A1 * B2 + A2 * B1) * (A1 * B2 + A2 * B1) =
          (A1 * B2 - A2 * B1) * (A1 * B2 - A2 * B1) + 4 * ((A1 * B2) * (A2 * B1)) := by
        rw [int_sq_add, int_sq_sub]
        have h4x : ∀ x : Int, 4 * x = 2 * x + 2 * x := fun x => by
          rw [← Int.add_mul]; rfl
        rw [h4x, Int.sub_eq_add_neg,
            Int.add_assoc (A1 * B2 * (A1 * B2) + A2 * B1 * (A2 * B1)),
            ← Int.add_assoc (-(2 * (A1 * B2 * (A2 * B1)))) (2 * (A1 * B2 * (A2 * B1))),
            int_neg_add, Int.zero_add]
      rw [hl, hr]
      have hsq := int_sq_nonneg (A1 * B2 - A2 * B1)
      have hmul := Int.mul_le_mul_of_nonneg_left hcross_sq (by decide : (0 : Int) ≤ 4)
      have hle := Int.add_le_add hsq hmul
      simpa [Int.zero_add] using hle
    exact int_le_of_sq_le_sq_nonneg
      (Int.add_nonneg (Int.mul_nonneg hA1 hB2) (Int.mul_nonneg hA2 hB1)) h4
  rw [int_sq_add, Int.add_mul, Int.mul_add, Int.mul_add]
  have hrhs_reorg : A1 * B1 + A1 * B2 + (A2 * B1 + A2 * B2) =
      (A1 * B1 + A2 * B2) + (A1 * B2 + A2 * B1) := by
    rw [Int.add_assoc (A1 * B1), Int.add_comm (A2 * B1) (A2 * B2),
        Int.add_left_comm (A1 * B2) (A2 * B2), ← Int.add_assoc (A1 * B1)]
  rw [hrhs_reorg]
  exact Int.add_le_add (Int.add_le_add h1 h2) hcross2

theorem cauchy_schwarz_frob {m n : Nat} (A B : Mat m n) :
    frobInner A B * frobInner A B ≤ frobNormSq A * frobNormSq B := by
  unfold frobNormSq frobInner
  induction m with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    have hA := finSum_nonneg k (fun i => finSum n (fun j => A i.castSucc j * A i.castSucc j))
      (fun i => finSum_nonneg n _ (fun j => int_sq_nonneg _))
    have hB := finSum_nonneg k (fun i => finSum n (fun j => B i.castSucc j * B i.castSucc j))
      (fun i => finSum_nonneg n _ (fun j => int_sq_nonneg _))
    have hArow := finSum_nonneg n (fun j => A (Fin.last k) j * A (Fin.last k) j) (fun j => int_sq_nonneg _)
    have hBrow := finSum_nonneg n (fun j => B (Fin.last k) j * B (Fin.last k) j) (fun j => int_sq_nonneg _)
    exact cauchy_schwarz_pair _ _ _ _ _ _ hA hB hArow hBrow
      (ih (fun i => A i.castSucc) (fun i => B i.castSucc))
      (cauchy_schwarz_fin n (A (Fin.last k)) (B (Fin.last k)))

theorem frobNormSq_add {m n : Nat} (A B : Mat m n) :
    frobNormSq (matAdd A B) = frobNormSq A + frobNormSq B + 2 * frobInner A B := by
  unfold frobNormSq frobInner matAdd
  have h1 : ∀ i, finSum n (fun j => (A i j + B i j) * (A i j + B i j)) =
      finSum n (fun j => A i j * A i j) + finSum n (fun j => B i j * B i j) +
      2 * finSum n (fun j => A i j * B i j) := by
    intro i
    rw [finSum_congr (fun j => int_sq_add (A i j) (B i j)), finSum_add, finSum_add, finSum_const_mul]
  rw [finSum_congr h1, finSum_add, finSum_add, finSum_const_mul]

theorem frobNormSq_sub {m n : Nat} (A B : Mat m n) :
    frobNormSq (matSub A B) = frobNormSq A + frobNormSq B - 2 * frobInner A B := by
  unfold frobNormSq frobInner matSub
  have h1 : ∀ i, finSum n (fun j => (A i j - B i j) * (A i j - B i j)) =
      finSum n (fun j => A i j * A i j) + finSum n (fun j => B i j * B i j) -
      2 * finSum n (fun j => A i j * B i j) := by
    intro i
    rw [finSum_congr (fun j => int_sq_sub (A i j) (B i j)), finSum_sub, finSum_add, finSum_const_mul]
  rw [finSum_congr h1, finSum_sub, finSum_add, finSum_const_mul]

-- ============================================================================
-- 4. Theorem T2a: Exact Chordal Metric Triangle Inequality
-- ============================================================================

/-- Exact Frobenius-metric chordal triangle inequality on arbitrary matrices/projectors:
    With d_c(P, Q) = ||P - Q||_F / sqrt(2), we have ||P - Q||_F^2 = 2 d_c^2(P, Q).
    Hence ||P - Q||_F^2 <= 2 a^2 and ||Q - R||_F^2 <= 2 b^2 imply ||P - R||_F^2 <= 2 (a + b)^2. -/
theorem chordal_triangle_inequality {d : Nat} (P Q R : Mat d d) (a b : Int)
    (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hPQ : frobNormSq (matSub P Q) ≤ 2 * (a * a))
    (hQR : frobNormSq (matSub Q R) ≤ 2 * (b * b)) :
    frobNormSq (matSub P R) ≤ 2 * ((a + b) * (a + b)) := by
  have hsplit : matSub P R = matAdd (matSub P Q) (matSub Q R) := by
    funext i j
    simp only [matSub, matAdd, Int.sub_eq_add_neg]
    rw [Int.add_assoc, ← Int.add_assoc (-Q i j) (Q i j), int_neg_add, Int.zero_add]
  rw [hsplit, frobNormSq_add]
  have hcs := cauchy_schwarz_frob (matSub P Q) (matSub Q R)
  have h2a2_nn : 0 ≤ 2 * (a * a) := Int.mul_nonneg (by decide) (int_sq_nonneg a)
  have hprod : frobNormSq (matSub P Q) * frobNormSq (matSub Q R) ≤ (2 * (a * b)) * (2 * (a * b)) := by
    rw [← int_two_sq_mul]
    exact Int.le_trans
      (Int.mul_le_mul_of_nonneg_right hPQ (frobNormSq_nonneg (matSub Q R)))
      (Int.mul_le_mul_of_nonneg_left hQR h2a2_nn)
  have hinner : frobInner (matSub P Q) (matSub Q R) ≤ 2 * (a * b) :=
    int_le_of_sq_le_sq_nonneg (Int.mul_nonneg (by decide) (Int.mul_nonneg ha hb))
      (Int.le_trans hcs hprod)
  have hexp : 2 * ((a + b) * (a + b)) = 2 * (a * a) + 2 * (b * b) + 2 * (2 * (a * b)) := by
    rw [int_sq_add, Int.mul_add, Int.mul_add]
  rw [hexp]
  exact Int.add_le_add (Int.add_le_add hPQ hQR)
    (Int.mul_le_mul_of_nonneg_left hinner (by decide : (0 : Int) ≤ 2))

-- ============================================================================
-- 5. Theorem T2b: GTR-Grassmann Post-Training Separation >= d_min - 2 * tau
-- ============================================================================

/-- Geodesic-Trust-Region (GTR-Grassmann) post-training separation theorem:
    If anchors (Pbar_i, Pbar_j) satisfy d_c(Pbar_i, Pbar_j) >= d_min (||Pbar_i - Pbar_j||_F^2 >= 2 d_min^2),
    and trained subspaces (P_i, P_j) remain inside the chordal ball of radius tau around their anchors
    (||P_i - Pbar_i||_F^2 <= 2 tau^2, ||P_j - Pbar_j||_F^2 <= 2 tau^2) with 2 tau < d_min,
    then post-training chordal separation is certified strictly positive:
      ||P_i - P_j||_F^2 >= 2 * (d_min - 2 * tau)^2 > 0. -/
theorem gtr_post_training_separation {d : Nat}
    (Pbar_i Pbar_j P_i P_j : Mat d d) (dmin tau : Int)
    (htau : 0 ≤ tau) (hgap : 2 * tau < dmin)
    (hanchor : 2 * (dmin * dmin) ≤ frobNormSq (matSub Pbar_i Pbar_j))
    (htr_i : frobNormSq (matSub P_i Pbar_i) ≤ 2 * (tau * tau))
    (htr_j : frobNormSq (matSub P_j Pbar_j) ≤ 2 * (tau * tau)) :
    2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) ≤ frobNormSq (matSub P_i P_j) ∧
    0 < 2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) := by
  have hs_pos : 0 < dmin - 2 * tau := Int.sub_pos.mpr hgap
  have hpos_rhs : 0 < 2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) :=
    Int.mul_pos (by decide) (Int.mul_pos hs_pos hs_pos)
  refine ⟨?_, hpos_rhs⟩
  have hflip_i : frobNormSq (matSub Pbar_i P_i) = frobNormSq (matSub P_i Pbar_i) := by
    unfold frobNormSq frobInner matSub
    apply finSum_congr; intro u
    apply finSum_congr; intro v
    have hneg : Pbar_i u v - P_i u v = -(P_i u v - Pbar_i u v) := by
      simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg, Int.add_comm]
    rw [hneg, Int.neg_mul_neg]
  have htr_i' : frobNormSq (matSub Pbar_i P_i) ≤ 2 * (tau * tau) := by
    rw [hflip_i]; exact htr_i
  cases Int.decLe (2 * ((dmin - 2 * tau) * (dmin - 2 * tau))) (frobNormSq (matSub P_i P_j)) with
  | isTrue hok => exact hok
  | isFalse hnot =>
    have hlt_ij : frobNormSq (matSub P_i P_j) < 2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) :=
      Int.lt_of_not_ge hnot
    let X : Mat d d := matSub P_i P_j
    let E : Mat d d := matAdd (matSub Pbar_i P_i) (matSub P_j Pbar_j)
    have hsum : matSub Pbar_i Pbar_j = matAdd X E := by
      funext u v
      simp only [X, E, matSub, matAdd, Int.sub_eq_add_neg]
      generalize Pbar_i u v = bi
      generalize Pbar_j u v = bj
      generalize P_i u v = pi
      generalize P_j u v = pj
      -- Goal: bi + -bj = pi + -pj + (bi + -pi + (pj + -bj))
      rw [Int.add_assoc pi (-pj), Int.add_comm (bi + -pi) (pj + -bj),
          ← Int.add_assoc (-pj) (pj + -bj), ← Int.add_assoc (-pj) pj (-bj),
          int_neg_add, Int.zero_add,
          Int.add_comm (-bj) (bi + -pi), ← Int.add_assoc pi (bi + -pi),
          Int.add_comm bi (-pi), ← Int.add_assoc pi (-pi) bi,
          int_add_neg, Int.zero_add]
    have hE_bound : frobNormSq E ≤ 2 * ((2 * tau) * (2 * tau)) := by
      have hadd := frobNormSq_add (matSub Pbar_i P_i) (matSub P_j Pbar_j)
      have hcs := cauchy_schwarz_frob (matSub Pbar_i P_i) (matSub P_j Pbar_j)
      have h2t2_nn : 0 ≤ 2 * (tau * tau) := Int.mul_nonneg (by decide) (int_sq_nonneg tau)
      have hprod : frobNormSq (matSub Pbar_i P_i) * frobNormSq (matSub P_j Pbar_j) ≤
          (2 * (tau * tau)) * (2 * (tau * tau)) :=
        Int.le_trans
          (Int.mul_le_mul_of_nonneg_right htr_i' (frobNormSq_nonneg _))
          (Int.mul_le_mul_of_nonneg_left htr_j h2t2_nn)
      have hin : frobInner (matSub Pbar_i P_i) (matSub P_j Pbar_j) ≤ 2 * (tau * tau) :=
        int_le_of_sq_le_sq_nonneg h2t2_nn (Int.le_trans hcs hprod)
      have hexp : 2 * ((2 * tau) * (2 * tau)) = 2 * (tau * tau) + 2 * (tau * tau) + 2 * (2 * (tau * tau)) := by
        rw [int_sq_mul]
        have h4 : (2 : Int) * (2 * 2 * (tau * tau)) = 2 * (tau * tau) + 2 * (tau * tau) + 2 * (2 * (tau * tau)) := by
          rw [Int.two_mul (2 * (tau * tau)), ← Int.add_assoc]
          have : (2 : Int) * (2 * 2 * (tau * tau)) = 8 * (tau * tau) := by rw [← Int.mul_assoc]; rfl
          rw [this]
          have h22 : (2 : Int) * (tau * tau) + 2 * (tau * tau) = 4 * (tau * tau) := by
            rw [← Int.add_mul]; rfl
          rw [h22, Int.add_assoc, h22, ← Int.add_mul]; rfl
        exact h4
      change frobNormSq (matAdd (matSub Pbar_i P_i) (matSub P_j Pbar_j)) ≤ _
      rw [hadd, hexp]
      exact Int.add_le_add (Int.add_le_add htr_i' htr_j)
        (Int.mul_le_mul_of_nonneg_left hin (by decide : (0 : Int) ≤ 2))
    have hcs_XE := cauchy_schwarz_frob X E
    have hX_le : frobNormSq X ≤ 2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) := Int.le_of_lt hlt_ij
    have hs_nn : 0 ≤ dmin - 2 * tau := Int.le_of_lt hs_pos
    have h2tau_nn : 0 ≤ 2 * tau := Int.mul_nonneg (by decide) htau
    have h2s2_nn : 0 ≤ 2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) :=
      Int.mul_nonneg (by decide) (int_sq_nonneg _)
    have hprod_XE : frobNormSq X * frobNormSq E ≤
        (2 * ((dmin - 2 * tau) * (2 * tau))) * (2 * ((dmin - 2 * tau) * (2 * tau))) := by
      rw [← int_two_sq_mul]
      exact Int.le_trans
        (Int.mul_le_mul_of_nonneg_right hX_le (frobNormSq_nonneg E))
        (Int.mul_le_mul_of_nonneg_left hE_bound h2s2_nn)
    have hin_XE : frobInner X E ≤ 2 * ((dmin - 2 * tau) * (2 * tau)) :=
      int_le_of_sq_le_sq_nonneg
        (Int.mul_nonneg (by decide) (Int.mul_nonneg hs_nn h2tau_nn))
        (Int.le_trans hcs_XE hprod_XE)
    have htot : frobNormSq (matSub Pbar_i Pbar_j) = frobNormSq X + frobNormSq E + 2 * frobInner X E := by
      rw [hsum, frobNormSq_add]
    have hstrict : frobNormSq (matSub Pbar_i Pbar_j) <
        2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) + 2 * ((2 * tau) * (2 * tau)) +
        2 * (2 * ((dmin - 2 * tau) * (2 * tau))) := by
      rw [htot]
      have h1 : frobNormSq X + frobNormSq E <
          2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) + 2 * ((2 * tau) * (2 * tau)) :=
        Int.add_lt_add_of_lt_of_le hlt_ij hE_bound
      exact Int.add_lt_add_of_lt_of_le h1 (Int.mul_le_mul_of_nonneg_left hin_XE (by decide : (0 : Int) ≤ 2))
    have hsq_id : 2 * (dmin * dmin) =
        2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) + 2 * ((2 * tau) * (2 * tau)) +
        2 * (2 * ((dmin - 2 * tau) * (2 * tau))) := by
      have hd : dmin = (dmin - 2 * tau) + (2 * tau) := (Int.sub_add_cancel dmin (2 * tau)).symm
      conv => lhs; rw [hd]
      rw [int_sq_add, Int.mul_add, Int.mul_add]
    rw [← hsq_id] at hstrict
    exact False.elim ((Int.not_le.mpr hstrict) hanchor)

-- ============================================================================
-- 6. Theorem T2c: Post-Training Subspace Overlap & Merged Cross-Talk Ceiling
-- ============================================================================

theorem proj_frobNormSq {d : Nat} {D r : Int} (P : ScaledProj d D r) :
    frobNormSq P.M = D * D * r := by
  unfold frobNormSq frobInner
  have h1 : ∀ i, finSum d (fun j => P.M i j * P.M i j) = D * P.M i i := by
    intro i
    have hsym : ∀ j, P.M i j * P.M i j = P.M i j * P.M j i := by
      intro j; rw [P.symm i j]
    rw [finSum_congr hsym]
    exact P.idem i i
  rw [finSum_congr h1, finSum_const_mul]
  change D * matTrace P.M = D * D * r
  rw [P.trace_eq, Int.mul_assoc]

theorem frobNormSq_mul_le {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    frobNormSq (matMul A B) ≤ frobNormSq A * frobNormSq B := by
  unfold frobNormSq frobInner matMul
  have hpt : ∀ i j, finSum k (fun t => A i t * B t j) * finSum k (fun t => A i t * B t j) ≤
      finSum k (fun t => A i t * A i t) * finSum k (fun t => B t j * B t j) := by
    intro i j
    exact cauchy_schwarz_fin k (fun t => A i t) (fun t => B t j)
  have hrow : ∀ i, finSum n (fun j => finSum k (fun t => A i t * B t j) * finSum k (fun t => A i t * B t j)) ≤
      finSum k (fun t => A i t * A i t) * finSum n (fun j => finSum k (fun t => B t j * B t j)) := by
    intro i
    rw [← finSum_const_mul]
    exact finSum_le_finSum n _ _ (fun j => hpt i j)
  have htot := finSum_le_finSum m _ _ hrow
  rw [finSum_mul_const] at htot
  rw [finSum_swap n k (fun j t => B t j * B t j)] at htot
  exact htot

theorem frobInner_mul_left_symm {d n : Nat} (P : Mat d d) (hP : ∀ i j, P i j = P j i)
    (A B : Mat d n) :
    frobInner (matMul P A) B = frobInner A (matMul P B) := by
  unfold frobInner matMul
  have hL : finSum d (fun i => finSum n (fun j => finSum d (fun t => P i t * A t j) * B i j)) =
      finSum d (fun i => finSum d (fun t => finSum n (fun j => P i t * A t j * B i j))) := by
    apply finSum_congr; intro i
    have h1 : ∀ j, finSum d (fun t => P i t * A t j) * B i j =
        finSum d (fun t => P i t * A t j * B i j) := by
      intro j; rw [← finSum_mul_const]
    rw [finSum_congr h1, finSum_swap n d]
  have hR : finSum d (fun t => finSum n (fun j => A t j * finSum d (fun i => P t i * B i j))) =
      finSum d (fun t => finSum d (fun i => finSum n (fun j => A t j * (P t i * B i j)))) := by
    apply finSum_congr; intro t
    have h1 : ∀ j, A t j * finSum d (fun i => P t i * B i j) =
        finSum d (fun i => A t j * (P t i * B i j)) := by
      intro j; rw [← finSum_const_mul]
    rw [finSum_congr h1, finSum_swap n d]
  rw [hL, hR, finSum_swap d d]
  apply finSum_congr; intro t
  apply finSum_congr; intro i
  apply finSum_congr; intro j
  rw [hP i t, Int.mul_assoc, Int.mul_left_comm (P t i) (A t j) (B i j)]

theorem proj_mul_frobNormSq {d : Nat} {D r : Int} (Pi Pj : ScaledProj d D r) :
    frobNormSq (matMul Pj.M Pi.M) = D * D * frobInner Pi.M Pj.M := by
  unfold frobNormSq
  rw [frobInner_mul_left_symm Pj.M Pj.symm Pi.M (matMul Pj.M Pi.M)]
  have hassoc : matMul Pj.M (matMul Pj.M Pi.M) = matScale D (matMul Pj.M Pi.M) := by
    funext i j
    simp only [matMul, matScale]
    have h1 : ∀ t, Pj.M i t * finSum d (fun s => Pj.M t s * Pi.M s j) =
        finSum d (fun s => (Pj.M i t * Pj.M t s) * Pi.M s j) := by
      intro t
      rw [← finSum_const_mul]
      apply finSum_congr; intro s; rw [Int.mul_assoc]
    rw [finSum_congr h1, finSum_swap d d]
    have h2 : ∀ s, finSum d (fun t => Pj.M i t * Pj.M t s * Pi.M s j) =
        D * Pj.M i s * Pi.M s j := by
      intro s
      rw [finSum_mul_const]
      have hid := Pj.idem i s
      unfold matMul at hid
      rw [hid]
    rw [finSum_congr h2, ← finSum_const_mul]
    apply finSum_congr; intro s; rw [Int.mul_assoc]
  rw [hassoc]
  have hscale : ∀ (c : Int) (X Y : Mat d d), frobInner X (matScale c Y) = c * frobInner X Y := by
    intro c X Y
    unfold frobInner matScale
    rw [← finSum_const_mul]
    apply finSum_congr; intro i
    rw [← finSum_const_mul]
    apply finSum_congr; intro j
    rw [Int.mul_left_comm]
  rw [hscale]
  have hcomm_tr : frobInner Pi.M (matMul Pj.M Pi.M) = frobInner (matMul Pi.M Pi.M) Pj.M := by
    unfold frobInner matMul
    have hL : finSum d (fun i => finSum d (fun j => Pi.M i j * finSum d (fun t => Pj.M i t * Pi.M t j))) =
        finSum d (fun i => finSum d (fun t => finSum d (fun j => Pi.M i j * Pj.M i t * Pi.M t j))) := by
      apply finSum_congr; intro i
      have h1 : ∀ j, Pi.M i j * finSum d (fun t => Pj.M i t * Pi.M t j) =
          finSum d (fun t => Pi.M i j * Pj.M i t * Pi.M t j) := by
        intro j; rw [← finSum_const_mul]; apply finSum_congr; intro t; rw [Int.mul_assoc]
      rw [finSum_congr h1, finSum_swap d d]
    have hR : finSum d (fun i => finSum d (fun t => finSum d (fun j => Pi.M i j * Pi.M j t) * Pj.M i t)) =
        finSum d (fun i => finSum d (fun t => finSum d (fun j => Pi.M i j * Pi.M j t * Pj.M i t))) := by
      apply finSum_congr; intro i
      apply finSum_congr; intro t
      rw [← finSum_mul_const]
    rw [hL, hR]
    apply finSum_congr; intro i
    apply finSum_congr; intro t
    apply finSum_congr; intro j
    rw [Pi.symm t j, Int.mul_assoc, Int.mul_assoc, Int.mul_comm (Pj.M i t) (Pi.M j t)]
  rw [hcomm_tr]
  have hidem_i : matMul Pi.M Pi.M = matScale D Pi.M := by
    funext i j; exact Pi.idem i j
  rw [hidem_i]
  have hscaleL : ∀ (c : Int) (X Y : Mat d d), frobInner (matScale c X) Y = c * frobInner X Y := by
    intro c X Y
    unfold frobInner matScale
    rw [← finSum_const_mul]
    apply finSum_congr; intro i
    rw [← finSum_const_mul]
    apply finSum_congr; intro j
    rw [Int.mul_assoc]
  rw [hscaleL, Int.mul_assoc]

/-- Theorem T2c (Merged Multi-LoRA Cross-Talk Ceiling):
    If trained rank-r orthogonal projectors Pi, Pj (scaled by D > 0) satisfy the GTR
    separation certificate, and adapters Ai, Aj lie in the column spans of Pi, Pj
    (Pi * Ai = D * Ai, Pj * Aj = D * Aj), then:
      (1) tr(Pi Pj) <= D^2 * r - (dmin - 2*tau)^2, and
      (2) D^2 * <Ai, Aj>_F^2 <= (D^2 * r - (dmin - 2*tau)^2) * ||Ai||_F^2 * ||Aj||_F^2. -/
theorem gtr_merged_crosstalk_ceiling {d n : Nat} {D r : Int}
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
      (D * D * r - (dmin - 2 * tau) * (dmin - 2 * tau)) * frobNormSq Ai * frobNormSq Aj := by
  have hsep := (gtr_post_training_separation Pbar_i Pbar_j Pi.M Pj.M dmin tau htau hgap
    hanchor htr_i htr_j).1
  have hsub := frobNormSq_sub Pi.M Pj.M
  rw [proj_frobNormSq Pi, proj_frobNormSq Pj] at hsub
  have hov : frobInner Pi.M Pj.M ≤ D * D * r - (dmin - 2 * tau) * (dmin - 2 * tau) := by
    rw [hsub] at hsep
    have h2 : 2 * frobInner Pi.M Pj.M ≤ 2 * (D * D * r - (dmin - 2 * tau) * (dmin - 2 * tau)) := by
      have h1 : 2 * ((dmin - 2 * tau) * (dmin - 2 * tau)) + 2 * frobInner Pi.M Pj.M ≤
          D * D * r + D * D * r := by
        have hle := Int.add_le_add_right hsep (2 * frobInner Pi.M Pj.M)
        rw [Int.sub_add_cancel] at hle
        exact hle
      rw [← Int.two_mul (D * D * r)] at h1
      rw [Int.mul_sub]
      have h2 := Int.sub_le_sub_right h1 (2 * ((dmin - 2 * tau) * (dmin - 2 * tau)))
      rw [Int.add_comm, Int.add_sub_cancel] at h2
      exact h2
    exact int_le_of_mul_le_mul_left_pos (by decide : (0 : Int) < 2) h2
  refine ⟨hov, ?_⟩
  have h_id : D * D * frobInner Ai Aj = frobInner (matMul (matMul Pj.M Pi.M) Ai) Aj := by
    have hassoc : matMul (matMul Pj.M Pi.M) Ai = matMul Pj.M (matMul Pi.M Ai) := by
      funext i j
      simp only [matMul]
      have hL : ∀ t, finSum d (fun s => Pj.M i s * Pi.M s t) * Ai t j =
          finSum d (fun s => Pj.M i s * (Pi.M s t * Ai t j)) := by
        intro t; rw [← finSum_mul_const]; apply finSum_congr; intro s; rw [Int.mul_assoc]
      have hR : ∀ s, Pj.M i s * finSum d (fun t => Pi.M s t * Ai t j) =
          finSum d (fun t => Pj.M i s * (Pi.M s t * Ai t j)) := by
        intro s; rw [← finSum_const_mul]
      rw [finSum_congr hL, finSum_swap d d, ← finSum_congr hR]
    rw [hassoc, frobInner_mul_left_symm Pj.M Pj.symm (matMul Pi.M Ai) Aj, hspan_i, hspan_j]
    unfold frobInner matScale
    rw [← finSum_const_mul]
    apply finSum_congr; intro i
    rw [← finSum_const_mul]
    apply finSum_congr; intro j
    rw [Int.mul_assoc D D, Int.mul_assoc D (Ai i j), Int.mul_left_comm (Ai i j) D (Aj i j)]
  have hcs := cauchy_schwarz_frob (matMul (matMul Pj.M Pi.M) Ai) Aj
  have hsubm := frobNormSq_mul_le (matMul Pj.M Pi.M) Ai
  have hstep1 : (D * D * frobInner Ai Aj) * (D * D * frobInner Ai Aj) ≤
      frobNormSq (matMul Pj.M Pi.M) * frobNormSq Ai * frobNormSq Aj := by
    rw [h_id]
    exact Int.le_trans hcs (Int.mul_le_mul_of_nonneg_right hsubm (frobNormSq_nonneg Aj))
  rw [proj_mul_frobNormSq Pi Pj] at hstep1
  have hD2pos : 0 < D * D := Int.mul_pos hD hD
  have hLHS : (D * D * frobInner Ai Aj) * (D * D * frobInner Ai Aj) =
      (D * D) * ((D * D) * (frobInner Ai Aj * frobInner Ai Aj)) := by
    rw [int_sq_mul (D * D) (frobInner Ai Aj), Int.mul_assoc]
  have hRHS : (D * D * frobInner Pi.M Pj.M) * frobNormSq Ai * frobNormSq Aj =
      (D * D) * (frobInner Pi.M Pj.M * frobNormSq Ai * frobNormSq Aj) := by
    rw [Int.mul_assoc (D * D) (frobInner Pi.M Pj.M), Int.mul_assoc (D * D)]
  rw [hLHS, hRHS] at hstep1
  have hcancel := int_le_of_mul_le_mul_left_pos hD2pos hstep1
  have hnorm_nn : 0 ≤ frobNormSq Ai * frobNormSq Aj :=
    Int.mul_nonneg (frobNormSq_nonneg Ai) (frobNormSq_nonneg Aj)
  have hstep2 : frobInner Pi.M Pj.M * (frobNormSq Ai * frobNormSq Aj) ≤
      (D * D * r - (dmin - 2 * tau) * (dmin - 2 * tau)) * (frobNormSq Ai * frobNormSq Aj) :=
    Int.mul_le_mul_of_nonneg_right hov hnorm_nn
  rw [← Int.mul_assoc, ← Int.mul_assoc] at hstep2
  exact Int.le_trans hcancel hstep2

/-- Sharpness counterexample for Negative Control #4 (tau >= d_min / 2):
    At the exact boundary tau = d_min / 2, post-training separation collapses to 0. -/
theorem gtr_boundary_collision_counterexample :
    ¬ (∀ dmin tau : Int, 0 < dmin → 2 * tau ≥ dmin → 0 < dmin - 2 * tau) := by
  intro h
  have h0 := h 2 1 (by decide) (by decide)
  exact absurd h0 (by decide)

#print axioms chordal_triangle_inequality
#print axioms gtr_post_training_separation
#print axioms gtr_merged_crosstalk_ceiling
#print axioms gtr_boundary_collision_counterexample

end GrassmannLora.T2
