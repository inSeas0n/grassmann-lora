/-
  T4: Exact Rational Cayley Orthogonality (Arbitrary Dimension n + Explicit 3x3 Witness)
      & Metadata-Inclusive Exact Byte-Accounting for Fiber-SafeKV.
  Pure Init-only Lean 4.37.0 (ZERO Mathlib, ZERO sorryAx, ZERO native_decide,
  ZERO grind, ZERO omega, ZERO Classical.choice; axioms <= {propext, Quot.sound}).
-/

namespace GrassmannLora.T4

-- ============================================================================
-- 1. Pure-Init Finite Matrix Algebra (Zero Choice)
-- ============================================================================

def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f (Fin.last n)

abbrev Mat (m n : Nat) := Fin m → Fin n → Int

def matId (n : Nat) : Mat n n := fun i j => if i = j then 1 else 0
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j + B i j
def matSub {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j - B i j
def matScale {m n : Nat} (c : Int) (A : Mat m n) : Mat m n := fun i j => c * A i j
def matT {m n : Nat} (A : Mat m n) : Mat n m := fun j i => A i j
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun t => A i t * B t j)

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

theorem finSum_swap (m n : Nat) (f : Fin m → Fin n → Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero => simp only [finSum]; exact (finSum_zero n).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add n]

private theorem int_add_neg (x : Int) : x + -x = 0 := by
  rw [← Int.sub_eq_add_neg, Int.sub_self]

private theorem int_neg_add (x : Int) : -x + x = 0 := by
  rw [Int.add_comm, int_add_neg]

theorem finSum_ite_eq (n : Nat) (t : Fin n) (f : Fin n → Int) :
    finSum n (fun i => if i = t then f i else 0) = f t := by
  induction n with
  | zero => exact Fin.elim0 t
  | succ k ih =>
    simp only [finSum]
    cases decEq (Fin.last k) t with
    | isTrue hlast =>
      subst hlast
      have hzero : finSum k (fun i => if i.castSucc = Fin.last k then f i.castSucc else 0) = 0 := by
        have hpt : ∀ i : Fin k, (if i.castSucc = Fin.last k then f i.castSucc else 0) = 0 := by
          intro i
          have hne : i.castSucc ≠ Fin.last k := Fin.ne_of_lt i.isLt
          exact ite_eq_right_iff.mpr (fun h => absurd h hne)
        rw [finSum_congr hpt]
        exact finSum_zero k
      rw [hzero, Int.zero_add]
      simp only [ite_true]
    | isFalse hnotlast =>
      have hne_val : t.val ≠ k := fun hv => hnotlast (Fin.ext hv.symm)
      have hlt : t.val < k := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ t.isLt) hne_val
      let t' : Fin k := ⟨t.val, hlt⟩
      have ht_eq : t = t'.castSucc := Fin.ext rfl
      rw [ht_eq]
      have h1 : finSum k (fun i => if i.castSucc = t'.castSucc then f i.castSucc else 0) =
          finSum k (fun i => if i = t' then f i.castSucc else 0) := by
        apply finSum_congr; intro i
        cases decEq i t' with
        | isTrue he => subst he; simp only [ite_true]
        | isFalse hne =>
          have hc : i.castSucc ≠ t'.castSucc := fun hc =>
            hne (Fin.ext (@congrArg (Fin (k + 1)) Nat _ _ Fin.val hc))
          simp only [hne, hc, ite_false]
      rw [h1, ih t' (fun i => f i.castSucc)]
      have hne_last : Fin.last k ≠ t'.castSucc := fun he => hnotlast (he.trans ht_eq.symm)
      simp only [hne_last, ite_false, Int.add_zero]

theorem matMul_assoc {a b c d : Nat} (A : Mat a b) (B : Mat b c) (C : Mat c d) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  have hL : ∀ t, finSum b (fun s => A i s * B s t) * C t j =
      finSum b (fun s => A i s * (B s t * C t j)) := by
    intro t; rw [← finSum_mul_const]; apply finSum_congr; intro s; rw [Int.mul_assoc]
  have hR : ∀ s, A i s * finSum c (fun t => B s t * C t j) =
      finSum c (fun t => A i s * (B s t * C t j)) := by
    intro s; rw [← finSum_const_mul]
  rw [finSum_congr hL, finSum_swap c b, ← finSum_congr hR]

theorem matMul_id_left {m n : Nat} (A : Mat m n) : matMul (matId m) A = A := by
  funext i j
  simp only [matMul, matId]
  have h : ∀ t, (if i = t then (1 : Int) else 0) * A t j = if t = i then A t j else 0 := by
    intro t
    cases decEq t i with
    | isTrue he => subst he; simp only [ite_true, Int.one_mul]
    | isFalse hne =>
      have hne' : i ≠ t := fun h => hne h.symm
      simp only [hne', hne, ite_false, Int.zero_mul]
  rw [finSum_congr h]
  exact finSum_ite_eq m i (fun t => A t j)

theorem matMul_id_right {m n : Nat} (A : Mat m n) : matMul A (matId n) = A := by
  funext i j
  simp only [matMul, matId]
  have h : ∀ t, A i t * (if t = j then (1 : Int) else 0) = if t = j then A i t else 0 := by
    intro t
    cases decEq t j with
    | isTrue he => subst he; simp only [ite_true, Int.mul_one]
    | isFalse hne => simp only [hne, ite_false, Int.mul_zero]
  rw [finSum_congr h]
  exact finSum_ite_eq n j (fun t => A i t)

theorem matMul_scale_left {m k n : Nat} (c : Int) (A : Mat m k) (B : Mat k n) :
    matMul (matScale c A) B = matScale c (matMul A B) := by
  funext i j
  simp only [matMul, matScale]
  rw [← finSum_const_mul]
  apply finSum_congr; intro t; rw [Int.mul_assoc]

theorem matMul_scale_right {m k n : Nat} (c : Int) (A : Mat m k) (B : Mat k n) :
    matMul A (matScale c B) = matScale c (matMul A B) := by
  funext i j
  simp only [matMul, matScale]
  rw [← finSum_const_mul]
  apply finSum_congr; intro t; rw [Int.mul_left_comm]

theorem matT_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    matT (matMul A B) = matMul (matT B) (matT A) := by
  funext i j
  simp only [matT, matMul]
  apply finSum_congr; intro t
  exact Int.mul_comm (A j t) (B t i)

theorem matT_scale {m n : Nat} (c : Int) (A : Mat m n) :
    matT (matScale c A) = matScale c (matT A) := by
  funext i j; rfl

theorem matT_id (n : Nat) : matT (matId n) = matId n := by
  funext i j
  simp only [matT, matId]
  cases decEq i j with
  | isTrue he => subst he; rfl
  | isFalse hne =>
    have hne' : j ≠ i := fun h => hne h.symm
    simp only [hne', hne, ite_false]

theorem matMul_add_left {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matAdd]
  rw [← finSum_add]
  apply finSum_congr; intro t; exact Int.add_mul (A i t) (B i t) (C t j)

theorem matMul_add_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matAdd]
  rw [← finSum_add]
  apply finSum_congr; intro t; exact Int.mul_add (A i t) (B t j) (C t j)

theorem matMul_sub_left {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matSub]
  rw [← finSum_sub]
  apply finSum_congr; intro t; exact Int.sub_mul (A i t) (B i t) (C t j)

theorem matMul_sub_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matSub]
  rw [← finSum_sub]
  apply finSum_congr; intro t; exact Int.mul_sub (A i t) (B t j) (C t j)

-- ============================================================================
-- 2. Theorem T4a: Universal Exact Rational Cayley Orthogonality (Arbitrary n)
-- ============================================================================

/-- (I + A) and (I - A) commute for every square matrix A. -/
theorem id_add_sub_comm {n : Nat} (A : Mat n n) :
    matMul (matAdd (matId n) A) (matSub (matId n) A) =
    matMul (matSub (matId n) A) (matAdd (matId n) A) := by
  rw [matMul_add_left, matMul_sub_right, matMul_sub_right,
      matMul_sub_left, matMul_add_right, matMul_add_right,
      matMul_id_left, matMul_id_left, matMul_id_right]
  funext i j
  simp only [matAdd, matSub]
  simp only [Int.sub_eq_add_neg, Int.neg_add]
  rw [Int.add_assoc, Int.add_left_comm (-A i j) (A i j), ← Int.add_assoc (matId n i j)]

/-- Theorem T4a (Universal Exact Rational Cayley Orthogonality):
    For ANY dimension n and ANY skew-symmetric integer matrix A (A^T = -A),
    let M = I_n + A and suppose N is its exact integer-scaled inverse (M N = delta * I_n
    and N M = delta * I_n). Then Q_tilde = (I_n - A) * N satisfies
      Q_tilde^T * Q_tilde = delta^2 * I_n   AND   Q_tilde * Q_tilde^T = delta^2 * I_n. -/
theorem cayley_exact_orthogonality {n : Nat} (A N : Mat n n) (delta : Int)
    (hskew : ∀ i j, A j i = -A i j)
    (hMN : matMul (matAdd (matId n) A) N = matScale delta (matId n))
    (hNM : matMul N (matAdd (matId n) A) = matScale delta (matId n)) :
    let Q := matMul (matSub (matId n) A) N
    matMul (matT Q) Q = matScale (delta * delta) (matId n) ∧
    matMul Q (matT Q) = matScale (delta * delta) (matId n) := by
  intro Q
  have hT_sub : matT (matSub (matId n) A) = matAdd (matId n) A := by
    funext i j
    simp only [matT, matSub, matAdd, matId]
    rw [hskew i j, Int.sub_neg]
    cases decEq i j with
    | isTrue he => subst he; rfl
    | isFalse hne =>
      have hne' : j ≠ i := fun h => hne h.symm
      simp only [hne', hne, ite_false]
  have hT_add : matT (matAdd (matId n) A) = matSub (matId n) A := by
    funext i j
    simp only [matT, matSub, matAdd, matId]
    rw [hskew i j, Int.sub_eq_add_neg]
    cases decEq i j with
    | isTrue he => subst he; rfl
    | isFalse hne =>
      have hne' : j ≠ i := fun h => hne h.symm
      simp only [hne', hne, ite_false]
  have hNT_sub : matMul (matT N) (matSub (matId n) A) = matScale delta (matId n) := by
    have h := congrArg matT hMN
    rw [matT_mul, hT_add, matT_scale, matT_id] at h
    exact h
  have hsub_NT : matMul (matSub (matId n) A) (matT N) = matScale delta (matId n) := by
    have h := congrArg matT hNM
    rw [matT_mul, hT_add, matT_scale, matT_id] at h
    exact h
  have hscale_mul : ∀ (c1 c2 : Int) (X : Mat n n),
      matScale c1 (matScale c2 X) = matScale (c1 * c2) X := by
    intro c1 c2 X; funext i j; simp only [matScale, Int.mul_assoc]
  have hQTQ : matMul (matT Q) Q = matScale (delta * delta) (matId n) := by
    change matMul (matT (matMul (matSub (matId n) A) N)) (matMul (matSub (matId n) A) N) = _
    rw [matT_mul, hT_sub, matMul_assoc, ← matMul_assoc (matAdd (matId n) A),
        id_add_sub_comm, matMul_assoc (matSub (matId n) A), hMN,
        matMul_scale_right, matMul_id_right, matMul_scale_right, hNT_sub, hscale_mul]
  have h2_id : matSub (matId n) A = matSub (matScale 2 (matId n)) (matAdd (matId n) A) := by
    funext i j
    simp only [matSub, matAdd, matScale, matId]
    rw [Int.two_mul, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add,
        ← Int.add_assoc, Int.add_assoc (if i = j then (1 : Int) else 0),
        int_add_neg, Int.add_zero]
  have hQ_eq : Q = matSub (matScale 2 N) (matScale delta (matId n)) := by
    change matMul (matSub (matId n) A) N = _
    rw [h2_id, matMul_sub_left, matMul_scale_left, matMul_id_left, hMN]
  have hQ_right : matMul N (matSub (matId n) A) = Q := by
    rw [h2_id, matMul_sub_right, matMul_scale_right, matMul_id_right, hNM, ← hQ_eq]
  have hQQT : matMul Q (matT Q) = matScale (delta * delta) (matId n) := by
    have hR : matT Q = matMul (matT N) (matAdd (matId n) A) := by
      change matT (matMul (matSub (matId n) A) N) = _
      rw [matT_mul, hT_sub]
    calc matMul Q (matT Q)
        = matMul (matMul N (matSub (matId n) A)) (matMul (matT N) (matAdd (matId n) A)) := by
          rw [hR, ← hQ_right]
      _ = matMul N (matMul (matMul (matSub (matId n) A) (matT N)) (matAdd (matId n) A)) := by
          rw [matMul_assoc, ← matMul_assoc (matSub (matId n) A)]
      _ = matMul N (matMul (matScale delta (matId n)) (matAdd (matId n) A)) := by
          rw [hsub_NT]
      _ = matScale (delta * delta) (matId n) := by
          rw [matMul_scale_left, matMul_id_left, matMul_scale_right, hNM, hscale_mul]
  exact ⟨hQTQ, hQQT⟩

-- Explicit 3x3 skew-symmetric Cayley witness (zero omega, zero Classical.choice)
def skew3 (a b c : Int) : Mat 3 3 := fun i j =>
  match i.val, j.val with
  | 0, 1 => a   | 0, 2 => b
  | 1, 0 => -a  | 1, 2 => c
  | 2, 0 => -b  | 2, 1 => -c
  | _, _ => 0

def adjIdPlusSkew3 (a b c : Int) : Mat 3 3 := fun i j =>
  match i.val, j.val with
  | 0, 0 => 1 + c * c       | 0, 1 => -a - b * c      | 0, 2 => -b + a * c
  | 1, 0 => a - b * c       | 1, 1 => 1 + b * b       | 1, 2 => -c - a * b
  | 2, 0 => b + a * c       | 2, 1 => c - a * b       | 2, 2 => 1 + a * a
  | _, _ => 0

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat k => exact Int.natCast_nonneg (k * k)
  | negSucc k =>
    have h : Int.negSucc k * Int.negSucc k = ((k + 1) * (k + 1) : Nat) := by
      simp [Int.negSucc_mul_negSucc]
    rw [h]; exact Int.natCast_nonneg _

private def u3 (a b c : Int) : Fin 3 → Int
  | ⟨0, _⟩ => c
  | ⟨1, _⟩ => -b
  | ⟨2, _⟩ => a

private def outerU3 (a b c : Int) : Mat 3 3 :=
  fun i j => u3 a b c i * u3 a b c j

private theorem finSum3 (f : Fin 3 → Int) :
    finSum 3 f = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ + f ⟨2, by decide⟩ := by
  simp only [finSum, Int.zero_add]
  rfl

theorem cayley_3x3_nonsingular_and_orthogonal (a b c : Int) :
    let A := skew3 a b c
    let N := adjIdPlusSkew3 a b c
    let delta := 1 + a * a + b * b + c * c
    let Q := matMul (matSub (matId 3) A) N
    0 < delta ∧
    matMul (matT Q) Q = matScale (delta * delta) (matId 3) ∧
    matMul Q (matT Q) = matScale (delta * delta) (matId 3) := by
  intro A N delta Q
  have hpos : 0 < delta := by
    have ha := int_sq_nonneg a
    have hb := int_sq_nonneg b
    have hc := int_sq_nonneg c
    have h1 : (0 : Int) < 1 := by decide
    have h2 : (0 : Int) < 1 + a * a := Int.add_pos_of_pos_of_nonneg h1 ha
    have h3 : (0 : Int) < 1 + a * a + b * b := Int.add_pos_of_pos_of_nonneg h2 hb
    exact Int.add_pos_of_pos_of_nonneg h3 hc
  have hskew : ∀ i j : Fin 3, A j i = -A i j := by
    intro i j
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ => simp [A, skew3]
    | ⟨0, _⟩, ⟨1, _⟩ => simp [A, skew3]
    | ⟨0, _⟩, ⟨2, _⟩ => simp [A, skew3]
    | ⟨1, _⟩, ⟨0, _⟩ => simp [A, skew3]
    | ⟨1, _⟩, ⟨1, _⟩ => simp [A, skew3]
    | ⟨1, _⟩, ⟨2, _⟩ => simp [A, skew3]
    | ⟨2, _⟩, ⟨0, _⟩ => simp [A, skew3]
    | ⟨2, _⟩, ⟨1, _⟩ => simp [A, skew3]
    | ⟨2, _⟩, ⟨2, _⟩ => simp [A, skew3]
  have hN_eq : N = matAdd (matSub (matId 3) A) (outerU3 a b c) := by
    funext i j
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ | ⟨0, _⟩, ⟨1, _⟩ | ⟨0, _⟩, ⟨2, _⟩
    | ⟨1, _⟩, ⟨0, _⟩ | ⟨1, _⟩, ⟨1, _⟩ | ⟨1, _⟩, ⟨2, _⟩
    | ⟨2, _⟩, ⟨0, _⟩ | ⟨2, _⟩, ⟨1, _⟩ | ⟨2, _⟩, ⟨2, _⟩ =>
      simp [N, A, adjIdPlusSkew3, matAdd, matSub, matId, skew3, outerU3, u3,
            Int.sub_eq_add_neg, Int.mul_neg, Int.mul_comm]
  have hAU : matMul A (outerU3 a b c) = fun _ _ => 0 := by
    funext i j
    unfold matMul; rw [finSum3]
    match i with
    | ⟨0, _⟩ =>
      simp only [A, skew3, outerU3, u3, Int.zero_mul, Int.zero_add, Int.mul_neg, Int.neg_mul]
      rw [← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm a b, int_neg_add]
    | ⟨1, _⟩ =>
      simp only [A, skew3, outerU3, u3, Int.zero_mul, Int.add_zero, Int.neg_mul]
      rw [← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm c a, int_neg_add]
    | ⟨2, _⟩ =>
      simp only [A, skew3, outerU3, u3, Int.zero_mul, Int.add_zero, Int.mul_neg, Int.neg_mul, Int.neg_neg]
      rw [← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm c b, int_neg_add]
  have hUA : matMul (outerU3 a b c) A = fun _ _ => 0 := by
    funext i j
    unfold matMul; rw [finSum3]
    match j with
    | ⟨0, _⟩ =>
      simp only [A, skew3, outerU3, u3, Int.mul_zero, Int.zero_add, Int.mul_neg, Int.neg_mul, Int.neg_neg]
      rw [Int.mul_assoc, Int.mul_assoc, Int.mul_comm b a, int_add_neg]
    | ⟨1, _⟩ =>
      simp only [A, skew3, outerU3, u3, Int.mul_zero, Int.add_zero, Int.mul_neg]
      rw [Int.mul_assoc, Int.mul_assoc, Int.mul_comm c a, int_add_neg]
    | ⟨2, _⟩ =>
      simp only [A, skew3, outerU3, u3, Int.mul_zero, Int.add_zero, Int.mul_neg, Int.neg_mul]
      rw [Int.mul_assoc, Int.mul_assoc, Int.mul_comm c b, int_add_neg]
  have hA2 : matMul A A = matSub (outerU3 a b c) (matScale (a * a + b * b + c * c) (matId 3)) := by
    funext i j
    unfold matMul; rw [finSum3]
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ =>
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, ite_true,
                 Int.zero_mul, Int.zero_add, Int.mul_one, Int.mul_neg]
      simp only [Int.sub_eq_add_neg, Int.neg_add]
      rw [Int.add_comm (c * c), Int.add_assoc (-(a * a) + -(b * b)), int_neg_add, Int.add_zero]
    | ⟨0, _⟩, ⟨1, _⟩ =>
      have h01 : (⟨0, by decide⟩ : Fin 3) ≠ ⟨1, by decide⟩ := by decide
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, h01, ite_false,
                 Int.mul_zero, Int.zero_add, Int.sub_zero, Int.mul_neg, Int.mul_comm]
    | ⟨0, _⟩, ⟨2, _⟩ =>
      have h02 : (⟨0, by decide⟩ : Fin 3) ≠ ⟨2, by decide⟩ := by decide
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, h02, ite_false,
                 Int.mul_zero, Int.zero_add, Int.add_zero, Int.sub_zero, Int.mul_comm]
    | ⟨1, _⟩, ⟨0, _⟩ =>
      have h10 : (⟨1, by decide⟩ : Fin 3) ≠ ⟨0, by decide⟩ := by decide
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, h10, ite_false,
                 Int.mul_zero, Int.zero_add, Int.sub_zero, Int.mul_neg, Int.mul_comm]
    | ⟨1, _⟩, ⟨1, _⟩ =>
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, ite_true,
                 Int.zero_mul, Int.add_zero, Int.mul_one, Int.mul_neg, Int.neg_mul, Int.neg_neg]
      simp only [Int.sub_eq_add_neg, Int.neg_add]
      rw [Int.add_comm (-(a * a)) (-(b * b)), Int.add_assoc (-(b * b)),
          ← Int.add_assoc (b * b), int_add_neg, Int.zero_add]
    | ⟨1, _⟩, ⟨2, _⟩ =>
      have h12 : (⟨1, by decide⟩ : Fin 3) ≠ ⟨2, by decide⟩ := by decide
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, h12, ite_false,
                 Int.mul_zero, Int.add_zero, Int.sub_zero, Int.mul_neg, Int.mul_comm]
    | ⟨2, _⟩, ⟨0, _⟩ =>
      have h20 : (⟨2, by decide⟩ : Fin 3) ≠ ⟨0, by decide⟩ := by decide
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, h20, ite_false,
                 Int.mul_zero, Int.zero_add, Int.add_zero, Int.sub_zero, Int.neg_mul_neg, Int.mul_comm]
    | ⟨2, _⟩, ⟨1, _⟩ =>
      have h21 : (⟨2, by decide⟩ : Fin 3) ≠ ⟨1, by decide⟩ := by decide
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, h21, ite_false,
                 Int.mul_zero, Int.add_zero, Int.sub_zero, Int.mul_neg, Int.mul_comm]
    | ⟨2, _⟩, ⟨2, _⟩ =>
      simp only [A, skew3, matSub, matScale, matId, outerU3, u3, ite_true,
                 Int.mul_zero, Int.add_zero, Int.mul_one, Int.neg_mul]
      simp only [Int.sub_eq_add_neg, Int.neg_add]
      rw [← Int.add_assoc (a * a), ← Int.add_assoc (a * a), int_add_neg, Int.zero_add]
  have hMN : matMul (matAdd (matId 3) A) N = matScale delta (matId 3) := by
    rw [hN_eq, matMul_add_right, matMul_add_left, matMul_sub_right, matMul_sub_right,
        matMul_add_left, matMul_id_left, matMul_id_left, matMul_id_left, matMul_id_right, hAU, hA2]
    funext i j
    simp only [matAdd, matSub, matScale, matId, delta, Int.add_zero]
    simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
    rw [Int.add_assoc (if i = j then (1 : Int) else 0),
        ← Int.add_assoc (-A i j) (A i j), int_neg_add, Int.zero_add]
    rw [Int.add_assoc (if i = j then (1 : Int) else 0),
        Int.add_assoc (-outerU3 a b c i j),
        Int.add_comm _ (outerU3 a b c i j), ← Int.add_assoc (-outerU3 a b c i j),
        int_neg_add, Int.zero_add]
    cases decEq i j with
    | isTrue he => subst he; simp only [ite_true, Int.mul_one, Int.add_assoc]
    | isFalse hne => simp only [hne, ite_false, Int.mul_zero, Int.add_zero]
  have hNM : matMul N (matAdd (matId 3) A) = matScale delta (matId 3) := by
    rw [hN_eq, matMul_add_left, matMul_sub_left, matMul_add_right, matMul_add_right,
        matMul_add_right, matMul_id_left, matMul_id_left, matMul_id_right, matMul_id_right, hUA, hA2]
    funext i j
    simp only [matAdd, matSub, matScale, matId, delta, Int.add_zero]
    simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
    rw [Int.add_assoc (if i = j then (1 : Int) else 0),
        ← Int.add_assoc (A i j) (-A i j), int_add_neg, Int.zero_add]
    rw [Int.add_assoc (if i = j then (1 : Int) else 0),
        Int.add_assoc (-outerU3 a b c i j),
        Int.add_comm _ (outerU3 a b c i j), ← Int.add_assoc (-outerU3 a b c i j),
        int_neg_add, Int.zero_add]
    cases decEq i j with
    | isTrue he => subst he; simp only [ite_true, Int.mul_one, Int.add_assoc]
    | isFalse hne => simp only [hne, ite_false, Int.mul_zero, Int.add_zero]
  have horth := cayley_exact_orthogonality A N delta hskew hMN hNM
  exact ⟨hpos, horth.1, horth.2⟩

-- ============================================================================
-- 3. Theorem T4b: Metadata-Inclusive Exact KV Bitrate Accounting (Wall H4)
-- ============================================================================

/-- Exact total bits per KV vector for Fiber-SafeKV:
      totalBits = r_s * b_hi + (d - r_s) * b_lo + metaBits. -/
def kvTotalBits (d rs bhi blo metaBits : Nat) : Nat :=
  rs * bhi + (d - rs) * blo + metaBits

/-- Exact byte-aligned storage per KV vector (ceiling division by 8). -/
def kvTotalBytes (d rs bhi blo metaBits : Nat) : Nat :=
  (kvTotalBits d rs bhi blo metaBits + 7) / 8

/-- Theorem T4b-1: Metadata-inclusive KV bitrate is monotone in r_s, b_hi, b_lo, and metaBits
    whenever b_hi >= b_lo. -/
theorem byte_exact_kv_bitrate_monotone
    (d rs1 rs2 bhi1 bhi2 blo1 blo2 meta1 meta2 : Nat)
    (_hrs1 : rs1 ≤ d) (hrs2 : rs2 ≤ d)
    (hrs : rs1 ≤ rs2) (hbhi : bhi1 ≤ bhi2) (hblo : blo1 ≤ blo2)
    (hmeta : meta1 ≤ meta2) (hord : blo2 ≤ bhi2) :
    kvTotalBits d rs1 bhi1 blo1 meta1 ≤ kvTotalBits d rs2 bhi2 blo2 meta2 ∧
    kvTotalBytes d rs1 bhi1 blo1 meta1 ≤ kvTotalBytes d rs2 bhi2 blo2 meta2 := by
  unfold kvTotalBytes kvTotalBits
  have h1 : rs1 * bhi1 ≤ rs1 * bhi2 := Nat.mul_le_mul_left rs1 hbhi
  have h2 : (d - rs1) * blo1 ≤ (d - rs1) * blo2 := Nat.mul_le_mul_left (d - rs1) hblo
  have h3 : rs1 * bhi2 + (d - rs1) * blo2 ≤ rs2 * bhi2 + (d - rs2) * blo2 := by
    have hsplit1 : d - rs1 = (rs2 - rs1) + (d - rs2) := by
      have ha : d = (rs2 - rs1) + (d - rs2) + rs1 := by
        rw [Nat.add_comm _ rs1, ← Nat.add_assoc, Nat.add_sub_of_le hrs, Nat.add_sub_of_le hrs2]
      exact Nat.sub_eq_of_eq_add ha
    have hsplit2 : rs2 = rs1 + (rs2 - rs1) := (Nat.add_sub_of_le hrs).symm
    calc rs1 * bhi2 + (d - rs1) * blo2
        = rs1 * bhi2 + ((rs2 - rs1) * blo2 + (d - rs2) * blo2) := by rw [hsplit1, Nat.add_mul]
      _ ≤ rs1 * bhi2 + ((rs2 - rs1) * bhi2 + (d - rs2) * blo2) :=
          Nat.add_le_add_left (Nat.add_le_add_right (Nat.mul_le_mul_left (rs2 - rs1) hord) _) _
      _ = (rs1 + (rs2 - rs1)) * bhi2 + (d - rs2) * blo2 := by
          rw [Nat.add_mul, Nat.add_assoc]
      _ = rs2 * bhi2 + (d - rs2) * blo2 := by rw [← hsplit2]
  have hbase : rs1 * bhi1 + (d - rs1) * blo1 ≤ rs2 * bhi2 + (d - rs2) * blo2 :=
    Nat.le_trans (Nat.add_le_add h1 h2) h3
  have hbits : rs1 * bhi1 + (d - rs1) * blo1 + meta1 ≤ rs2 * bhi2 + (d - rs2) * blo2 + meta2 :=
    Nat.add_le_add hbase hmeta
  exact ⟨hbits, Nat.div_le_div_right (Nat.add_le_add_right hbits 7)⟩

/-- Theorem T4b-2 (Anti-Free-Safety-Bits Wall H4):
    Whenever r_s >= 1, r_s <= d, and b_hi > b_lo, exact metadata-inclusive bitrate
    STRICTLY exceeds uniform b_lo (totalBits > d * b_lo). -/
theorem kv_bitrate_strict_above_lo (d rs bhi blo metaBits : Nat)
    (hrs_pos : 1 ≤ rs) (hrs_le : rs ≤ d) (hhi : blo < bhi) :
    d * blo < kvTotalBits d rs bhi blo metaBits := by
  unfold kvTotalBits
  have hd : d = rs + (d - rs) := (Nat.add_sub_of_le hrs_le).symm
  conv => lhs; rw [hd, Nat.add_mul]
  have hstrict : rs * blo < rs * bhi := Nat.mul_lt_mul_of_pos_left hhi (Nat.lt_of_lt_of_le Nat.zero_lt_one hrs_pos)
  have h1 : rs * blo + (d - rs) * blo < rs * bhi + (d - rs) * blo :=
    Nat.add_lt_add_right hstrict _
  exact Nat.lt_of_lt_of_le h1 (Nat.le_add_right _ metaBits)

/-- Theorem T4b-3: Exact byte-ceiling bounds: totalBits <= 8 * totalBytes < totalBits + 8. -/
theorem kv_byte_ceiling_exact (d rs bhi blo metaBits : Nat) :
    kvTotalBits d rs bhi blo metaBits ≤ 8 * kvTotalBytes d rs bhi blo metaBits ∧
    8 * kvTotalBytes d rs bhi blo metaBits < kvTotalBits d rs bhi blo metaBits + 8 := by
  unfold kvTotalBytes
  generalize kvTotalBits d rs bhi blo metaBits = n
  have hdiv : 8 * ((n + 7) / 8) + (n + 7) % 8 = n + 7 := Nat.div_add_mod (n + 7) 8
  have hmod : (n + 7) % 8 < 8 := Nat.mod_lt (n + 7) (by decide)
  have hmod_le : (n + 7) % 8 ≤ 7 := Nat.le_of_lt_succ hmod
  refine ⟨?_, ?_⟩
  · -- n <= 8 * ((n+7)/8): since 8*q + r = n + 7 and r <= 7, n + r <= n + 7 = 8*q + r
    have h1 : n + (n + 7) % 8 ≤ 8 * ((n + 7) / 8) + (n + 7) % 8 := by
      rw [hdiv]; exact Nat.add_le_add_left hmod_le n
    exact Nat.le_of_add_le_add_right h1
  · have h1 : 8 * ((n + 7) / 8) ≤ n + 7 := by
      conv => rhs; rw [← hdiv]
      exact Nat.le_add_right _ _
    exact Nat.lt_succ_of_le h1

/-- Theorem T4b-4: Exact 2.000 bpd Hybrid SafeKV+EZ budget conservation witness. -/
theorem hybrid_safekv_ez_exact_2bpd :
    4 + 16 + 68 + 40 = 128 ∧
    4 * 8 + 16 * 3 + 68 * 2 + 40 * 1 = 128 * 2 ∧
    4 + 16 + 52 + 56 = 128 ∧
    4 * 8 + 16 * 3 + 52 * 2 + 56 * 1 + 16 = 128 * 2 := by
  decide

/-- Counterexample for Negative Control #7 (omitting r_s * b_hi from effective bitrate). -/
theorem free_safety_fiber_bits_false :
    ¬ (kvTotalBits 128 4 8 2 0 ≤ 128 * 2) := by
  decide

#print axioms cayley_exact_orthogonality
#print axioms cayley_3x3_nonsingular_and_orthogonal
#print axioms byte_exact_kv_bitrate_monotone
#print axioms kv_bitrate_strict_above_lo
#print axioms kv_byte_ceiling_exact
#print axioms hybrid_safekv_ez_exact_2bpd
#print axioms free_safety_fiber_bits_false

end GrassmannLora.T4
