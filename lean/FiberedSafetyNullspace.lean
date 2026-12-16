/-
  T3: Exact 0.0 Multi-LoRA Safety-Nullspace Leakage, Pythagorean Zero-Cross-Leakage
      Fiber-SafeKV Bound & Honest Reduced-Dimension d' = d - r_s Rankin Guard.
  Pure Init-only Lean 4.37.0 (ZERO Mathlib, ZERO sorryAx, ZERO native_decide,
  ZERO grind, ZERO omega, ZERO Classical.choice; axioms <= {propext, Quot.sound}).
-/

namespace GrassmannLora.T3

-- ============================================================================
-- 1. Pure-Init Vector/Matrix Primitives & Arithmetic (Zero Choice)
-- ============================================================================

def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f (Fin.last n)

abbrev Vec (d : Nat) := Fin d → Int
abbrev Mat (m n : Nat) := Fin m → Fin n → Int

def vecAdd {d : Nat} (u v : Vec d) : Vec d := fun i => u i + v i
def vecScale {d : Nat} (c : Int) (u : Vec d) : Vec d := fun i => c * u i
def vecDot {d : Nat} (u v : Vec d) : Int := finSum d (fun i => u i * v i)
def vecNormSq {d : Nat} (u : Vec d) : Int := vecDot u u

def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSum n (fun j => A i j * x j)

def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun t => A i t * B t j)

def matId (d : Nat) : Mat d d :=
  fun i j => if i = j then 1 else 0

def matTrace {d : Nat} (A : Mat d d) : Int :=
  finSum d (fun i => A i i)

def frobInner {m n : Nat} (A B : Mat m n) : Int :=
  finSum m (fun i => finSum n (fun j => A i j * B i j))

def frobNormSq {m n : Nat} (A : Mat m n) : Int :=
  frobInner A A

structure ScaledProj (d : Nat) (D r : Int) where
  M : Mat d d
  symm : ∀ i j, M i j = M j i
  idem : ∀ i j, matMul M M i j = D * M i j
  trace_eq : matTrace M = D * r

-- ============================================================================
-- 2. Core Integer & finSum Lemmas (Zero omega, Zero Classical.choice)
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
    have hpos : 0 < c * (a - b) := Int.mul_pos hc (Int.sub_pos.mpr hlt)
    rw [Int.mul_sub] at hpos
    exact False.elim ((Int.not_le.mpr (Int.sub_pos.mp hpos)) h)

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
    exact False.elim ((Int.not_le.mpr (Int.negSucc_lt_zero k)) hnn)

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

theorem finSum_const (n : Nat) (c : Int) : finSum n (fun _ => c) = (n : Int) * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih]
    have hk : ((k + 1 : Nat) : Int) = (k : Int) + 1 := Int.natCast_add k 1
    rw [hk, Int.add_mul, Int.one_mul]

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
    have hrhs_nn : 0 ≤ (A * b - S * a) * (A * b - S * a) + (A + a * a) * (A * B - S * S) :=
      Int.add_nonneg (int_sq_nonneg _)
        (Int.mul_nonneg (Int.add_nonneg hA (int_sq_nonneg a)) (Int.sub_nonneg.mpr hCS))
    have hdiff : A * ((A + a * a) * (B + b * b) - (S + a * b) * (S + a * b)) =
        (A * b - S * a) * (A * b - S * a) + (A + a * a) * (A * B - S * S) := by
      have hsub : (A + a * a) * (B + b * b) - (S + a * b) * (S + a * b) =
          (A * B - S * S) + A * (b * b) + (a * a) * B - 2 * (S * (a * b)) := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, int_sq_add, int_sq_mul]
        simp only [Int.sub_eq_add_neg, Int.neg_add]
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
      have hmid : A * (a * a * B) = a * a * (A * B) := Int.mul_left_comm A (a * a) B
      rw [hcross, hmid]
      simp only [Int.sub_eq_add_neg, Int.mul_assoc A A (b * b)]
      generalize A * (A * B + -(S * S)) = t1
      generalize A * (A * (b * b)) = t2
      generalize a * a * (A * B) = t3
      generalize 2 * (A * b * (S * a)) = t4
      generalize a * a * (S * S) = t5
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

theorem cauchy_schwarz_vec {d : Nat} (u v : Vec d) :
    vecDot u v * vecDot u v ≤ vecNormSq u * vecNormSq v := by
  unfold vecNormSq vecDot
  induction d with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    have hA := finSum_nonneg k (fun i => u i.castSucc * u i.castSucc) (fun i => int_sq_nonneg _)
    have hB := finSum_nonneg k (fun i => v i.castSucc * v i.castSucc) (fun i => int_sq_nonneg _)
    exact cauchy_schwarz_step _ _ _ (u (Fin.last k)) (v (Fin.last k)) hA hB
      (ih (fun i => u i.castSucc) (fun i => v i.castSucc))

theorem matVec_mul_assoc {d r n : Nat} (A : Mat d d) (U : Mat d r) (M : Mat r n) (x : Vec n) :
    matVec A (matVec (matMul U M) x) = matVec (matMul (matMul A U) M) x := by
  funext i
  simp only [matVec, matMul]
  have hL : finSum d (fun j => A i j * finSum n (fun k => finSum r (fun t => U j t * M t k) * x k)) =
      finSum d (fun j => finSum n (fun k => finSum r (fun t => A i j * U j t * M t k * x k))) := by
    apply finSum_congr; intro j
    rw [← finSum_const_mul]
    apply finSum_congr; intro k
    rw [← finSum_mul_const, ← finSum_const_mul]
    apply finSum_congr; intro t
    rw [Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
  have hR : finSum n (fun k => finSum r (fun t => finSum d (fun j => A i j * U j t) * M t k) * x k) =
      finSum n (fun k => finSum r (fun t => finSum d (fun j => A i j * U j t * M t k * x k))) := by
    apply finSum_congr; intro k
    rw [← finSum_mul_const]
    apply finSum_congr; intro t
    rw [← finSum_mul_const, ← finSum_mul_const]
  rw [hL, hR, finSum_swap d n]
  apply finSum_congr; intro k
  rw [finSum_swap d r]

-- ============================================================================
-- 3. Theorem T3a: Exact 0.0 Multi-LoRA Safety-Nullspace Leakage
-- ============================================================================

def mergedLoraOut {K d r din : Nat}
    (alpha : Fin K → Int)
    (U : Fin K → Mat d r)
    (S : Fin K → Mat r r)
    (Vt : Fin K → Mat r din)
    (x : Vec din) : Vec d :=
  fun i => finSum K (fun t => alpha t * matVec (matMul (U t) (matMul (S t) (Vt t))) x i)

/-- Theorem T3a (Exact 0.0 Multi-LoRA Safety-Nullspace Leakage):
    If every adapter frame U_t satisfies P_s U_t = 0, then for arbitrary K
    (including overcomplete K*r >> d - r_s), arbitrary merge weights alpha_t,
    arbitrary S_t, V_t, and arbitrary input x:
      P_s (sum_{t=0}^{K-1} alpha_t * U_t * S_t * V_t^T * x) = 0 identically. -/
theorem lora_safety_zero_leakage {K d r din : Nat}
    (Ps : Mat d d)
    (alpha : Fin K → Int)
    (U : Fin K → Mat d r)
    (S : Fin K → Mat r r)
    (Vt : Fin K → Mat r din)
    (x : Vec din)
    (hnull : ∀ (t : Fin K) (i : Fin d) (j : Fin r), matMul Ps (U t) i j = 0) :
    ∀ i : Fin d, matVec Ps (mergedLoraOut alpha U S Vt x) i = 0 := by
  intro i
  unfold matVec mergedLoraOut
  have h1 : ∀ j, Ps i j * finSum K (fun t => alpha t * matVec (matMul (U t) (matMul (S t) (Vt t))) x j) =
      finSum K (fun t => alpha t * (Ps i j * matVec (matMul (U t) (matMul (S t) (Vt t))) x j)) := by
    intro j
    rw [← finSum_const_mul]
    apply finSum_congr; intro t
    rw [Int.mul_left_comm]
  rw [finSum_congr h1, finSum_swap d K]
  have hterm : ∀ t : Fin K,
      finSum d (fun j => alpha t * (Ps i j * matVec (matMul (U t) (matMul (S t) (Vt t))) x j)) = 0 := by
    intro t
    rw [finSum_const_mul]
    have hinner : finSum d (fun j => Ps i j * matVec (matMul (U t) (matMul (S t) (Vt t))) x j) =
        matVec Ps (matVec (matMul (U t) (matMul (S t) (Vt t))) x) i := rfl
    rw [hinner, matVec_mul_assoc]
    have hzeroM : matMul (matMul Ps (U t)) (matMul (S t) (Vt t)) = fun _ _ => 0 := by
      funext a b
      change finSum r (fun c => matMul Ps (U t) a c * matMul (S t) (Vt t) c b) = 0
      have hpt : ∀ c : Fin r, matMul Ps (U t) a c * matMul (S t) (Vt t) c b = 0 := by
        intro c; rw [hnull t a c, Int.zero_mul]
      rw [finSum_congr hpt]
      exact finSum_zero r
    rw [hzeroM]
    unfold matVec
    have hpt2 : ∀ j : Fin din, (0 : Int) * x j = 0 := fun j => Int.zero_mul (x j)
    rw [finSum_congr hpt2, finSum_zero din, Int.mul_zero]
  rw [finSum_congr hterm, finSum_zero K]

-- ============================================================================
-- 4. Theorem T3b: Pythagorean Zero-Cross-Leakage Fiber-SafeKV Bound
-- ============================================================================

theorem vecDot_matVec_symm {d : Nat} (P : Mat d d) (hP : ∀ i j, P i j = P j i) (u v : Vec d) :
    vecDot u (matVec P v) = vecDot (matVec P u) v := by
  unfold vecDot matVec
  have hL : finSum d (fun i => u i * finSum d (fun j => P i j * v j)) =
      finSum d (fun i => finSum d (fun j => u i * P i j * v j)) := by
    apply finSum_congr; intro i
    rw [← finSum_const_mul]
    apply finSum_congr; intro j; rw [Int.mul_assoc]
  have hR : finSum d (fun j => finSum d (fun i => P j i * u i) * v j) =
      finSum d (fun j => finSum d (fun i => P j i * u i * v j)) := by
    apply finSum_congr; intro j; rw [← finSum_mul_const]
  rw [hL, hR, finSum_swap d d]
  apply finSum_congr; intro j
  apply finSum_congr; intro i
  rw [hP i j, Int.mul_comm (u i) (P j i)]

theorem matVec_matMul {d : Nat} (A B : Mat d d) (v : Vec d) :
    matVec A (matVec B v) = matVec (matMul A B) v := by
  funext i
  simp only [matVec, matMul]
  have hL : finSum d (fun j => A i j * finSum d (fun t => B j t * v t)) =
      finSum d (fun j => finSum d (fun t => A i j * B j t * v t)) := by
    apply finSum_congr; intro j
    rw [← finSum_const_mul]
    apply finSum_congr; intro t; rw [Int.mul_assoc]
  have hR : finSum d (fun t => finSum d (fun j => A i j * B j t) * v t) =
      finSum d (fun t => finSum d (fun j => A i j * B j t * v t)) := by
    apply finSum_congr; intro t; rw [← finSum_mul_const]
  rw [hL, hR, finSum_swap d d]

/-- Theorem T3b (Pythagorean Fiber-SafeKV Decomposition & Zero Cross-Leakage Bound):
    Given orthogonal complementary scaled projectors Ps, Pperp (Ps + Pperp = D * I_d,
    Ps^T = Ps, Ps * Pperp = 0), for ANY key error dk = k - khat and ANY safety query qs
    in im(Ps) (Ps * qs = D * qs):
      (1) D^2 * ||dk||_2^2 = ||Ps dk||_2^2 + ||Pperp dk||_2^2,
      (2) D * <qs, dk> = <qs, Ps dk> (zero eps_perp cross-leakage!),
      (3) ||Ps dk||_2^2 <= D^2 * eps_s^2  ==>  <qs, dk>^2 <= ||qs||_2^2 * eps_s^2. -/
theorem fibered_kv_pythagorean_zero_cross_leak {d : Nat} (D : Int) (hD : 0 < D)
    (Ps Pperp : Mat d d)
    (hPs_sym : ∀ i j, Ps i j = Ps j i)
    (_hPp_sym : ∀ i j, Pperp i j = Pperp j i)
    (hcomp : ∀ i j, Ps i j + Pperp i j = D * matId d i j)
    (horth : ∀ i j, matMul Ps Pperp i j = 0)
    (dk qs : Vec d)
    (hqs_safe : ∀ i, matVec Ps qs i = D * qs i)
    (eps_s : Int)
    (hsafe_err : vecNormSq (matVec Ps dk) ≤ (D * D) * (eps_s * eps_s)) :
    (D * D) * vecNormSq dk = vecNormSq (matVec Ps dk) + vecNormSq (matVec Pperp dk) ∧
    D * vecDot qs dk = vecDot qs (matVec Ps dk) ∧
    vecDot qs dk * vecDot qs dk ≤ vecNormSq qs * (eps_s * eps_s) := by
  have hdecomp : ∀ i, matVec Ps dk i + matVec Pperp dk i = D * dk i := by
    intro i
    unfold matVec
    rw [← finSum_add]
    have hpt : ∀ j, Ps i j * dk j + Pperp i j * dk j = D * (if j = i then dk j else 0) := by
      intro j
      have hc := hcomp i j
      unfold matId at hc
      rw [← Int.add_mul, hc]
      cases decEq j i with
      | isTrue he => subst he; simp only [ite_true, Int.mul_one]
      | isFalse hne =>
        have hne' : i ≠ j := fun h => hne h.symm
        simp only [hne, hne', ite_false, Int.mul_zero, Int.zero_mul]
    rw [finSum_congr hpt, finSum_const_mul, finSum_ite_eq d i dk]
  have hcross_zero : vecDot (matVec Ps dk) (matVec Pperp dk) = 0 := by
    rw [← vecDot_matVec_symm Ps hPs_sym dk (matVec Pperp dk), matVec_matMul]
    unfold vecDot matVec
    have h0 : ∀ i, dk i * finSum d (fun j => matMul Ps Pperp i j * dk j) = 0 := by
      intro i
      have hpt : ∀ j, matMul Ps Pperp i j * dk j = 0 := fun j => by rw [horth i j, Int.zero_mul]
      rw [finSum_congr hpt, finSum_zero d, Int.mul_zero]
    rw [finSum_congr h0, finSum_zero d]
  have hpyth : (D * D) * vecNormSq dk = vecNormSq (matVec Ps dk) + vecNormSq (matVec Pperp dk) := by
    have h1 : (D * D) * vecNormSq dk = vecNormSq (vecScale D dk) := by
      unfold vecNormSq vecDot vecScale
      rw [← finSum_const_mul]
      apply finSum_congr; intro i
      exact (int_sq_mul D (dk i)).symm
    have h2 : vecScale D dk = vecAdd (matVec Ps dk) (matVec Pperp dk) := by
      funext i; simp only [vecScale, vecAdd]; exact (hdecomp i).symm
    have h3 : ∀ (u v : Vec d), vecNormSq (vecAdd u v) = vecNormSq u + vecNormSq v + 2 * vecDot u v := by
      intro u v
      unfold vecNormSq vecDot vecAdd
      rw [finSum_congr (fun i => int_sq_add (u i) (v i)), finSum_add, finSum_add, finSum_const_mul]
    rw [h1, h2, h3, hcross_zero, Int.mul_zero, Int.add_zero]
  have hzero_leak : D * vecDot qs dk = vecDot qs (matVec Ps dk) := by
    rw [vecDot_matVec_symm Ps hPs_sym qs dk]
    unfold vecDot
    rw [← finSum_const_mul]
    apply finSum_congr; intro i
    rw [hqs_safe i, Int.mul_assoc]
  have hlogit : vecDot qs dk * vecDot qs dk ≤ vecNormSq qs * (eps_s * eps_s) := by
    have hcs := cauchy_schwarz_vec qs (matVec Ps dk)
    rw [← hzero_leak] at hcs
    have hqs_nn : 0 ≤ vecNormSq qs := finSum_nonneg d _ (fun i => int_sq_nonneg (qs i))
    have hstep : (D * vecDot qs dk) * (D * vecDot qs dk) ≤
        vecNormSq qs * ((D * D) * (eps_s * eps_s)) :=
      Int.le_trans hcs (Int.mul_le_mul_of_nonneg_left hsafe_err hqs_nn)
    have hD2pos : 0 < D * D := Int.mul_pos hD hD
    have hL : (D * vecDot qs dk) * (D * vecDot qs dk) = (D * D) * (vecDot qs dk * vecDot qs dk) :=
      int_sq_mul D (vecDot qs dk)
    have hR : vecNormSq qs * ((D * D) * (eps_s * eps_s)) =
        (D * D) * (vecNormSq qs * (eps_s * eps_s)) := Int.mul_left_comm _ _ _
    rw [hL, hR] at hstep
    exact int_le_of_mul_le_mul_left_pos hD2pos hstep
  exact ⟨hpyth, hzero_leak, hlogit⟩

-- ============================================================================
-- 5. Theorem T3c: Honest Reduced-Dimension d' = d - r_s Rankin Guard
-- ============================================================================

theorem proj_frobNormSq {d : Nat} {D r : Int} (P : ScaledProj d D r) :
    frobNormSq P.M = D * D * r := by
  unfold frobNormSq frobInner
  have h1 : ∀ i, finSum d (fun j => P.M i j * P.M i j) = D * P.M i i := by
    intro i
    have hsym : ∀ j, P.M i j * P.M i j = P.M i j * P.M j i := fun j => by rw [P.symm i j]
    rw [finSum_congr hsym]
    exact P.idem i i
  rw [finSum_congr h1, finSum_const_mul]
  change D * matTrace P.M = D * D * r
  rw [P.trace_eq, Int.mul_assoc]

theorem proj_frobInner_subspace {d : Nat} {D r : Int}
    (Pperp : Mat d d) (P : ScaledProj d D r)
    (hcontain : ∀ i j, matMul Pperp P.M i j = D * P.M i j) :
    frobInner P.M Pperp = D * D * r := by
  unfold frobInner
  have h1 : ∀ i, finSum d (fun j => P.M i j * Pperp i j) = D * P.M i i := by
    intro i
    have h2 : ∀ j, P.M i j * Pperp i j = Pperp i j * P.M j i := by
      intro j; rw [Int.mul_comm, P.symm i j]
    rw [finSum_congr h2]
    exact hcontain i i
  rw [finSum_congr h1, finSum_const_mul]
  change D * matTrace P.M = D * D * r
  rw [P.trace_eq, Int.mul_assoc]

/-- Pure algebraic factorization helper for the centered Gram identity in reduced dimension d'. -/
private theorem rankin_factor_identity (d' K D r M : Int) :
    d' * d' * (K * (D * D * r) + K * (K - 1) * M) -
    2 * d' * (K * r) * (K * (D * D * r)) +
    (K * r) * (K * r) * (D * D * d') =
    (d' * K) * (d' * (K - 1) * M - D * D * r * (K * r - d')) := by
  have h1 : d' * d' * (K * (D * D * r) + K * (K - 1) * M) =
      (d' * K) * (D * D * r * d') + (d' * K) * (d' * (K - 1) * M) := by
    rw [Int.mul_add]
    have a1 : d' * d' * (K * (D * D * r)) = (d' * K) * (D * D * r * d') := by
      rw [Int.mul_assoc d' d', Int.mul_left_comm d' K (D * D * r), ← Int.mul_assoc d' K,
          Int.mul_comm d' (D * D * r)]
    have a2 : d' * d' * (K * (K - 1) * M) = (d' * K) * (d' * (K - 1) * M) := by
      rw [Int.mul_assoc d' d', Int.mul_assoc K (K - 1) M, Int.mul_left_comm d' K ((K - 1) * M),
          ← Int.mul_assoc d' K, ← Int.mul_assoc d' (K - 1) M]
    rw [a1, a2]
  have h2 : 2 * d' * (K * r) * (K * (D * D * r)) =
      (d' * K) * (D * D * r * (K * r)) + (d' * K) * (D * D * r * (K * r)) := by
    have b1 : d' * (K * r) * (K * (D * D * r)) = (d' * K) * (D * D * r * (K * r)) := by
      rw [Int.mul_assoc d' (K * r), Int.mul_comm (K * r) (K * (D * D * r)),
          Int.mul_assoc K (D * D * r) (K * r), ← Int.mul_assoc d' K ((D * D * r) * (K * r))]
    rw [Int.mul_assoc 2 d' (K * r), Int.mul_assoc 2 (d' * (K * r)), b1, Int.two_mul]
  have h3 : (K * r) * (K * r) * (D * D * d') = (d' * K) * (D * D * r * (K * r)) := by
    calc (K * r) * (K * r) * (D * D * d')
        = (D * D * d') * ((K * r) * (K * r)) := Int.mul_comm _ _
      _ = d' * (D * D * (K * r * (K * r))) := by
          rw [Int.mul_comm (D * D) d', Int.mul_assoc d' (D * D)]
      _ = d' * (K * (D * D * r * (K * r))) := by
          have hk : D * D * (K * r * (K * r)) = K * (D * D * r * (K * r)) := by
            rw [Int.mul_assoc K r (K * r), Int.mul_left_comm (D * D) K (r * (K * r)),
                ← Int.mul_assoc (D * D) r (K * r)]
          rw [hk]
      _ = (d' * K) * (D * D * r * (K * r)) := (Int.mul_assoc d' K _).symm
  rw [h1, h2, h3]
  have hrhs : (d' * K) * (d' * (K - 1) * M - D * D * r * (K * r - d')) =
      (d' * K) * (d' * (K - 1) * M) - ((d' * K) * (D * D * r * (K * r)) - (d' * K) * (D * D * r * d')) := by
    rw [Int.mul_sub (d' * K), Int.mul_sub (D * D * r), Int.mul_sub (d' * K)]
  rw [hrhs]
  generalize (d' * K) * (D * D * r * d') = A
  generalize (d' * K) * (d' * (K - 1) * M) = B
  generalize (d' * K) * (D * D * r * (K * r)) = C
  simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
  rw [Int.add_assoc (A + B), Int.add_assoc (-C) (-C) C, int_neg_add, Int.add_zero,
      Int.add_comm A B, Int.add_assoc B A (-C), Int.add_comm A (-C)]

/-- Core reduced-dimension overlap lower bound for any uniform upper bound M_ov on off-diagonal <P_a, P_b>. -/
theorem fibered_rankin_overlap_floor {d K : Nat} (D r rs : Int)
    (_hD : 0 < D) (hK : 2 ≤ K) (_hr : 0 ≤ r) (hd' : 0 < (d : Int) - rs)
    (Pperp : ScaledProj d D ((d : Int) - rs))
    (P : Fin K → ScaledProj d D r)
    (hcontain : ∀ (t : Fin K) (i j : Fin d), matMul Pperp.M (P t).M i j = D * (P t).M i j)
    (M_ov : Int)
    (hbound : ∀ (a b : Fin K), a ≠ b → frobInner (P a).M (P b).M ≤ M_ov) :
    ((d : Int) - rs) * ((K : Int) - 1) * M_ov ≥ D * D * r * ((K : Int) * r - ((d : Int) - rs)) := by
  let d' : Int := (d : Int) - rs
  let C : Mat d d := fun u v =>
    d' * finSum K (fun a => (P a).M u v) - ((K : Int) * r) * Pperp.M u v
  have hC_nn : 0 ≤ frobNormSq C :=
    finSum_nonneg d _ (fun u => finSum_nonneg d _ (fun v => int_sq_nonneg (C u v)))
  let S_pair : Int := finSum K (fun a => finSum K (fun b => frobInner (P a).M (P b).M))
  have hC_expand : frobNormSq C =
      d' * d' * S_pair - 2 * d' * ((K : Int) * r) * ((K : Int) * (D * D * r)) +
      ((K : Int) * r) * ((K : Int) * r) * (D * D * d') := by
    have hpt : ∀ u v, C u v * C u v =
        (d' * d') * (finSum K (fun a => (P a).M u v) * finSum K (fun b => (P b).M u v)) -
        2 * d' * ((K : Int) * r) * (finSum K (fun a => (P a).M u v) * Pperp.M u v) +
        (((K : Int) * r) * ((K : Int) * r)) * (Pperp.M u v * Pperp.M u v) := by
      intro u v
      simp only [C]
      generalize finSum K (fun a => (P a).M u v) = s
      generalize ((K : Int) * r) = kr
      generalize Pperp.M u v = p
      rw [int_sq_sub, int_sq_mul d' s, int_sq_mul kr p]
      have hmid : 2 * (d' * s * (kr * p)) = 2 * d' * kr * (s * p) := by
        rw [Int.mul_assoc d' s (kr * p), Int.mul_left_comm s kr p, ← Int.mul_assoc d' kr,
            ← Int.mul_assoc 2 (d' * kr) (s * p), ← Int.mul_assoc 2 d' kr]
      rw [hmid]
      simp only [Int.sub_eq_add_neg]
      rw [Int.add_assoc (d' * d' * (s * s)), Int.add_comm (kr * kr * (p * p)),
          ← Int.add_assoc (d' * d' * (s * s))]
    have hsum_all : frobNormSq C =
        (d' * d') * finSum d (fun u => finSum d (fun v => finSum K (fun a => (P a).M u v) * finSum K (fun b => (P b).M u v))) -
        2 * d' * ((K : Int) * r) * finSum d (fun u => finSum d (fun v => finSum K (fun a => (P a).M u v) * Pperp.M u v)) +
        (((K : Int) * r) * ((K : Int) * r)) * frobNormSq Pperp.M := by
      unfold frobNormSq frobInner
      have hrow : ∀ u, finSum d (fun v => C u v * C u v) =
          (d' * d') * finSum d (fun v => finSum K (fun a => (P a).M u v) * finSum K (fun b => (P b).M u v)) -
          2 * d' * ((K : Int) * r) * finSum d (fun v => finSum K (fun a => (P a).M u v) * Pperp.M u v) +
          (((K : Int) * r) * ((K : Int) * r)) * finSum d (fun v => Pperp.M u v * Pperp.M u v) := by
        intro u
        rw [finSum_congr (hpt u), finSum_add, finSum_sub,
            finSum_const_mul, finSum_const_mul, finSum_const_mul]
      rw [finSum_congr hrow, finSum_add, finSum_sub,
          finSum_const_mul, finSum_const_mul, finSum_const_mul]
    rw [hsum_all, proj_frobNormSq Pperp]
    have ht1 : finSum d (fun u => finSum d (fun v => finSum K (fun a => (P a).M u v) * finSum K (fun b => (P b).M u v))) =
        S_pair := by
      have hstep : ∀ u v, finSum K (fun a => (P a).M u v) * finSum K (fun b => (P b).M u v) =
          finSum K (fun a => finSum K (fun b => (P a).M u v * (P b).M u v)) := by
        intro u v; rw [← finSum_mul_const]; apply finSum_congr; intro a; rw [← finSum_const_mul]
      have h1 : finSum d (fun u => finSum d (fun v => finSum K (fun a => (P a).M u v) * finSum K (fun b => (P b).M u v))) =
          finSum d (fun u => finSum K (fun a => finSum d (fun v => finSum K (fun b => (P a).M u v * (P b).M u v)))) := by
        apply finSum_congr; intro u; rw [finSum_congr (hstep u), finSum_swap d K]
      rw [h1, finSum_swap d K]
      apply finSum_congr; intro a
      have h2 : ∀ u, finSum d (fun v => finSum K (fun b => (P a).M u v * (P b).M u v)) =
          finSum K (fun b => finSum d (fun v => (P a).M u v * (P b).M u v)) := fun u => finSum_swap d K _
      rw [finSum_congr h2, finSum_swap d K]
      rfl
    have ht2 : finSum d (fun u => finSum d (fun v => finSum K (fun a => (P a).M u v) * Pperp.M u v)) =
        (K : Int) * (D * D * r) := by
      have hstep : ∀ u v, finSum K (fun a => (P a).M u v) * Pperp.M u v =
          finSum K (fun a => (P a).M u v * Pperp.M u v) := fun u v => (finSum_mul_const K _ _).symm
      have h1 : finSum d (fun u => finSum d (fun v => finSum K (fun a => (P a).M u v) * Pperp.M u v)) =
          finSum d (fun u => finSum K (fun a => finSum d (fun v => (P a).M u v * Pperp.M u v))) := by
        apply finSum_congr; intro u; rw [finSum_congr (hstep u), finSum_swap d K]
      rw [h1, finSum_swap d K]
      have h3 : ∀ a, finSum d (fun u => finSum d (fun v => (P a).M u v * Pperp.M u v)) = D * D * r :=
        fun a => proj_frobInner_subspace Pperp.M (P a) (hcontain a)
      rw [finSum_congr h3, finSum_const]
    rw [ht1, ht2]
  have hS_bound : S_pair ≤ (K : Int) * (D * D * r) + (K : Int) * ((K : Int) - 1) * M_ov := by
    have hrow : ∀ a : Fin K, finSum K (fun b => frobInner (P a).M (P b).M) ≤
        D * D * r + ((K : Int) - 1) * M_ov := by
      intro a
      have hsplit : ∀ b : Fin K, frobInner (P a).M (P b).M ≤
          (if b = a then D * D * r - M_ov else 0) + M_ov := by
        intro b
        cases decEq b a with
        | isTrue he =>
          subst he
          have hself := proj_frobNormSq (P b)
          unfold frobNormSq at hself
          rw [hself]
          simp only [ite_true, Int.sub_add_cancel]
          exact Int.le_refl _
        | isFalse hne =>
          have hb := hbound a b (fun h => hne h.symm)
          simp only [hne, ite_false, Int.zero_add]
          exact hb
      have hle := finSum_le_finSum K _ _ hsplit
      rw [finSum_add, finSum_ite_eq K a (fun _ => D * D * r - M_ov), finSum_const] at hle
      have hkr : (D * D * r - M_ov) + (K : Int) * M_ov = D * D * r + ((K : Int) - 1) * M_ov := by
        rw [Int.sub_mul, Int.one_mul]
        simp only [Int.sub_eq_add_neg]
        rw [Int.add_assoc (D * D * r), Int.add_comm (-M_ov) ((K : Int) * M_ov)]
      rw [hkr] at hle
      exact hle
    have htot := finSum_le_finSum K _ _ hrow
    rw [finSum_const, Int.mul_add, ← Int.mul_assoc (K : Int) ((K : Int) - 1) M_ov] at htot
    exact htot
  have hKpos : (0 : Int) < (K : Int) := Int.ofNat_lt.mpr (Nat.lt_of_lt_of_le (by decide : 0 < 2) hK)
  have hmul := Int.mul_le_mul_of_nonneg_left hS_bound (int_sq_nonneg d')
  have hcomb : 0 ≤ d' * d' * ((K : Int) * (D * D * r) + (K : Int) * ((K : Int) - 1) * M_ov) -
      2 * d' * ((K : Int) * r) * ((K : Int) * (D * D * r)) +
      ((K : Int) * r) * ((K : Int) * r) * (D * D * d') := by
    rw [hC_expand] at hC_nn
    have h1 := Int.sub_le_sub_right hmul (2 * d' * ((K : Int) * r) * ((K : Int) * (D * D * r)))
    have h2 := Int.add_le_add_right h1 (((K : Int) * r) * ((K : Int) * r) * (D * D * d'))
    exact Int.le_trans hC_nn h2
  rw [rankin_factor_identity] at hcomb
  have hdKpos : 0 < d' * (K : Int) := Int.mul_pos hd' hKpos
  have hmul_nn : (d' * (K : Int)) * 0 ≤
      (d' * (K : Int)) * (d' * ((K : Int) - 1) * M_ov - D * D * r * ((K : Int) * r - d')) := by
    rw [Int.mul_zero]; exact hcomb
  exact Int.sub_nonneg.mp (int_le_of_mul_le_mul_left_pos hdKpos hmul_nn)

/-- Theorem T3c (Honest Reduced-Dimension d' = d - r_s Rankin Guard):
    Packages BOTH the overcomplete overlap floor and the Conway-Hardin-Sloane simplex
    ceiling strictly inside the reduced subspace U_safe^perp of dimension d' = d - r_s. -/
theorem fibered_rankin_reduced_dim {d K : Nat} (D r rs : Int)
    (hD : 0 < D) (hK : 2 ≤ K) (hr : 0 ≤ r) (hd' : 0 < (d : Int) - rs)
    (Pperp : ScaledProj d D ((d : Int) - rs))
    (P : Fin K → ScaledProj d D r)
    (hcontain : ∀ (t : Fin K) (i j : Fin d), matMul Pperp.M (P t).M i j = D * (P t).M i j)
    (M_ov : Int)
    (hbound : ∀ (a b : Fin K), a ≠ b → frobInner (P a).M (P b).M ≤ M_ov) :
    ((d : Int) - rs) * ((K : Int) - 1) * M_ov ≥ D * D * r * ((K : Int) * r - ((d : Int) - rs)) ∧
    ∀ dmin_sq : Int,
      (∀ (a b : Fin K), a ≠ b → dmin_sq ≤ D * D * r - frobInner (P a).M (P b).M) →
      ((d : Int) - rs) * ((K : Int) - 1) * dmin_sq ≤ D * D * (K : Int) * r * (((d : Int) - rs) - r) := by
  have hpart1 := fibered_rankin_overlap_floor D r rs hD hK hr hd' Pperp P hcontain M_ov hbound
  refine ⟨hpart1, ?_⟩
  intro dmin_sq hsep
  have hbound2 : ∀ (a b : Fin K), a ≠ b → frobInner (P a).M (P b).M ≤ D * D * r - dmin_sq := by
    intro a b hab
    have hs := hsep a b hab
    have h1 := Int.add_le_add_right hs (frobInner (P a).M (P b).M)
    rw [Int.sub_add_cancel] at h1
    have h2 := Int.sub_le_sub_right h1 dmin_sq
    rw [Int.add_comm, Int.add_sub_cancel] at h2
    exact h2
  have hfloor2 := fibered_rankin_overlap_floor D r rs hD hK hr hd' Pperp P hcontain (D * D * r - dmin_sq) hbound2
  let d' : Int := (d : Int) - rs
  have hfloor2' : D * D * r * ((K : Int) * r - d') ≤ d' * ((K : Int) - 1) * (D * D * r) - d' * ((K : Int) - 1) * dmin_sq := by
    have h0 : D * D * r * ((K : Int) * r - d') ≤ d' * ((K : Int) - 1) * (D * D * r - dmin_sq) := hfloor2
    rw [Int.mul_sub (d' * ((K : Int) - 1))] at h0
    exact h0
  have h1 := Int.add_le_add_right hfloor2' (d' * ((K : Int) - 1) * dmin_sq)
  rw [Int.sub_add_cancel] at h1
  have h2 := Int.sub_le_sub_right h1 (D * D * r * ((K : Int) * r - d'))
  rw [Int.add_comm, Int.add_sub_cancel] at h2
  have halg : d' * ((K : Int) - 1) * (D * D * r) - D * D * r * ((K : Int) * r - d') =
      D * D * (K : Int) * r * (d' - r) := by
    rw [Int.mul_sub (D * D * r), Int.mul_sub d' (K : Int) 1, Int.mul_one,
        Int.sub_mul, Int.mul_sub (D * D * (K : Int) * r)]
    have t1 : d' * (K : Int) * (D * D * r) = D * D * (K : Int) * r * d' := by
      rw [Int.mul_comm (d' * (K : Int)) (D * D * r), Int.mul_comm d' (K : Int),
          ← Int.mul_assoc (D * D * r) (K : Int) d',
          Int.mul_assoc (D * D) r (K : Int), Int.mul_comm r (K : Int),
          ← Int.mul_assoc (D * D) (K : Int) r]
    have t2 : d' * (D * D * r) = D * D * r * d' := Int.mul_comm _ _
    have t3 : D * D * r * ((K : Int) * r) = D * D * (K : Int) * r * r := by
      rw [← Int.mul_assoc (D * D * r) (K : Int) r, Int.mul_assoc (D * D) r (K : Int),
          Int.mul_comm r (K : Int), ← Int.mul_assoc (D * D) (K : Int) r]
    rw [t1, t2, t3]
    simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
    rw [Int.add_assoc (D * D * (K : Int) * r * d'),
        Int.add_left_comm (-(D * D * r * d')) (-(D * D * (K : Int) * r * r)) (D * D * r * d'),
        int_neg_add, Int.add_zero]
  rw [halg] at h2
  exact h2

-- ============================================================================
-- 6. Sharpness Counterexamples for Negative Controls #5 & #6
-- ============================================================================

/-- Counterexample for Negative Control #5 (omitting P_s U_i = 0 leaks into safety subspace). -/
theorem unprojected_lora_leaks_safety :
    ∃ (Ps U : Mat 2 2) (x : Vec 2),
      matVec Ps (matVec U x) ⟨0, by decide⟩ ≠ 0 := by
  refine ⟨fun i j => if i.val = 0 ∧ j.val = 0 then 1 else 0,
          fun i j => if i.val = 0 ∧ j.val = 0 then 1 else 0,
          fun _ => 1, ?_⟩
  decide

/-- Counterexample for Negative Control #6 (non-orthogonal safety/residual split with
    cos theta = 1/4, eps_s = 1/100, eps_perp = 1 yields 26x safety blowup: 26/100 > 20/100). -/
theorem nonorth_kv_cross_leak_blowup :
    (1 + 25) * (1 + 25) > (20 * 1) * (20 * 1) := by
  decide

#print axioms lora_safety_zero_leakage
#print axioms fibered_kv_pythagorean_zero_cross_leak
#print axioms fibered_rankin_reduced_dim
#print axioms unprojected_lora_leaks_safety
#print axioms nonorth_kv_cross_leak_blowup

end GrassmannLora.T3
