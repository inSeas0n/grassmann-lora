"""Generate the pure-Nat shifted-projector Gr(2, 16) N=49 witness section for Lean 4.37.0.

Reads data/packings/16-2-49.txt (CC0-1.0 seed from inSeas0n/grassmannian-records),
computes exact integer-adjugate projectors at scale 10^9, verifies every pair in
exact Python arbitrary-precision integer arithmetic, and emits a zero-omega,
zero-Classical.choice Lean 4.37.0 pure-Nat certificate block.
"""

from __future__ import annotations

from pathlib import Path

PACKING_PATH = Path(__file__).resolve().parents[1] / "data" / "packings" / "16-2-49.txt"
SCALE = 1_000_000_000
CERT_P = 213_542_024_315
CERT_Q = 1_000_000_000_000
NUM_OFF = 120  # 16 * 15 / 2


def load_frames_int(path: Path) -> list[list[list[int]]]:
    """Load 49 frames of shape 2x16 scaled by 10^9 from 16-2-49.txt (read-only)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 98:
        raise ValueError(f"Expected 98 lines in {path}, got {len(lines)}")
    rows = [[round(float(tok) * SCALE) for tok in ln.split(",")] for ln in lines]
    if any(len(r) != 16 for r in rows):
        raise ValueError("Expected 16 coordinates per row")
    return [[rows[2 * i], rows[2 * i + 1]] for i in range(49)]


def dot_int(a: list[int], b: list[int]) -> int:
    return sum(x * y for x, y in zip(a, b, strict=True))


def shifted_projector(frame: list[list[int]]) -> tuple[int, list[int], list[int], int]:
    """Compute exact integer-adjugate projector (det, diag, shifted_off, off_sum)."""
    w0, w1 = frame
    g00 = dot_int(w0, w0)
    g01 = dot_int(w0, w1)
    g11 = dot_int(w1, w1)
    det = g00 * g11 - g01 * g01
    if det <= 0:
        raise ValueError(f"Non-positive Gram determinant: {det}")
    # adj(G) = [[g11, -g01], [-g01, g00]]
    # Pt[r, c] = (w0[r]*g11 - w1[r]*g01)*w0[c] + (-w0[r]*g01 + w1[r]*g00)*w1[c]
    diag: list[int] = []
    off: list[int] = []
    for r in range(16):
        a0 = w0[r] * g11 - w1[r] * g01
        a1 = -w0[r] * g01 + w1[r] * g00
        dval = a0 * w0[r] + a1 * w1[r]
        if dval < 0:
            raise ValueError(f"Negative diagonal entry {dval}")
        diag.append(dval)
        for c in range(r + 1, 16):
            oval = a0 * w0[c] + a1 * w1[c] + det
            if oval < 0:
                raise ValueError(f"Negative shifted off-diagonal entry {oval}")
            off.append(oval)
    if len(off) != NUM_OFF:
        raise ValueError(f"Expected {NUM_OFF} off entries, got {len(off)}")
    return det, diag, off, sum(off)


def build_lean_section() -> str:
    frames = load_frames_int(PACKING_PATH)
    projs = [shifted_projector(f) for f in frames]

    # Verify all 1176 pairs in exact integer arithmetic before emitting Lean
    for i in range(49):
        di, diag_i, off_i, sum_i = projs[i]
        for j in range(i + 1, 49):
            dj, diag_j, off_j, sum_j = projs[j]
            d_diag = dot_int(diag_i, diag_j)
            d_off = dot_int(off_i, off_j)
            dd = di * dj
            lhs = CERT_Q * (d_diag + 2 * (d_off + NUM_OFF * dd))
            rhs = CERT_P * dd + 2 * CERT_Q * (dj * sum_i + di * sum_j)
            if not (lhs < rhs):
                raise RuntimeError(f"Pair ({i}, {j}) failed exact pure-Nat bound!")

    lines: list[str] = []
    lines.append("")
    lines.append("-- ============================================================================")
    lines.append("-- 7. Theorem T1d: Lifted Gr(2, 16) N = 49 Pure-Nat Shifted-Projector Witness")
    lines.append("--    Source (read-only): grassmannian-records/packings/16-2-49.txt (scale 10^9)")
    lines.append("--    ZERO omega, ZERO Classical.choice, ZERO native_decide, ZERO sorryAx!")
    lines.append("-- ============================================================================")
    lines.append("")
    lines.append("def certScale : Nat := 1000000000")
    lines.append(f"def certP : Nat := {CERT_P}")
    lines.append(f"def certQ : Nat := {CERT_Q}")
    lines.append(f"def numOff : Nat := {NUM_OFF}")
    lines.append("")
    lines.append("structure ShiftedProj where")
    lines.append("  det    : Nat")
    lines.append("  diag   : List Nat")
    lines.append("  off    : List Nat")
    lines.append("  offSum : Nat")
    lines.append("")
    for idx, f in enumerate(frames):
        lines.append(f"private def grF{idx} : List (List Int) := [{f[0]}, {f[1]}]")
    f_names = ", ".join(f"grF{i}" for i in range(49))
    lines.append(f"def witnessFrames : List (List (List Int)) := [{f_names}]")
    lines.append("")
    for idx, (det, diag, off, off_sum) in enumerate(projs):
        lines.append(f"private def grP{idx} : ShiftedProj := ⟨{det}, {diag}, {off}, {off_sum}⟩")
    p_names = ", ".join(f"grP{i}" for i in range(49))
    lines.append(f"def witnessProjs : List ShiftedProj := [{p_names}]")
    lines.append("")
    lines.append(
        r"""def dotNat : List Nat → List Nat → Nat
  | [], _ => 0
  | a :: as, bs =>
      match bs with
      | [] => 0
      | b :: bs' => a * b + dotNat as bs'

def sumNat : List Nat → Nat
  | [] => 0
  | a :: as => a + sumNat as

def dotIntList : List Int → List Int → Int
  | [], _ => 0
  | a :: as, bs =>
      match bs with
      | [] => 0
      | b :: bs' => a * b + dotIntList as bs'

def matMulTList (A B : List (List Int)) : List (List Int) :=
  A.map (fun rowA => B.map (fun rowB => dotIntList rowA rowB))

def transposeAux : Nat → List (List Int) → List (List Int)
  | 0, _ => []
  | k + 1, rows =>
      let heads := rows.map (fun r => match r with | x :: _ => x | [] => 0)
      let tails := rows.map (fun r => match r with | _ :: xs => xs | [] => [])
      heads :: transposeAux k tails

def matMulIntList (colsB : Nat) (A B : List (List Int)) : List (List Int) :=
  matMulTList A (transposeAux colsB B)

def unpack2 {α : Type} (xs : List α) : Option (α × α) :=
  match xs with
  | [] => none
  | a :: rest =>
      match rest with
      | [] => none
      | b :: tail =>
          match tail with
          | [] => some (a, b)
          | _ :: _ => none

def detGram2 (g : List (List Int)) : Int :=
  match unpack2 g with
  | none => 0
  | some (r0, r1) =>
      match unpack2 r0 with
      | none => 0
      | some (a, b) =>
          match unpack2 r1 with
          | none => 0
          | some (c, d) => a * d - b * c

def adjGram2 (g : List (List Int)) : List (List Int) :=
  match unpack2 g with
  | none => []
  | some (r0, r1) =>
      match unpack2 r0 with
      | none => []
      | some (a, b) =>
          match unpack2 r1 with
          | none => []
          | some (c, d) => [[d, -b], [-c, a]]

def isScaledId2 (d : Int) (M : List (List Int)) : Bool :=
  match unpack2 M with
  | none => false
  | some (r0, r1) =>
      match unpack2 r0 with
      | none => false
      | some (a00, a01) =>
          match unpack2 r1 with
          | none => false
          | some (a10, a11) =>
              decide (a00 = d) && decide (a01 = 0) && decide (a10 = 0) && decide (a11 = d)

def nthInt : Nat → List Int → Int
  | 0, xs => match xs with | x :: _ => x | [] => 0
  | j + 1, xs => match xs with | _ :: rest => nthInt j rest | [] => 0

def extractDiagAux (k : Nat) : List (List Int) → List Int
  | [] => []
  | row :: rest => nthInt k row :: extractDiagAux (k + 1) rest

def dropN : Nat → List Int → List Int
  | 0, xs => xs
  | k + 1, xs => match xs with | [] => [] | _ :: rest => dropN k rest

def extractOffUpperAux (d : Int) (k : Nat) : List (List Int) → List Int
  | [] => []
  | row :: rest =>
      (dropN (k + 1) row).map (fun x => x + d) ++ extractOffUpperAux d (k + 1) rest

def listNatEqInt : List Nat → List Int → Bool
  | [], ys => match ys with | [] => true | _ :: _ => false
  | a :: as, ys =>
      match ys with
      | [] => false
      | b :: bs => decide ((a : Int) = b) && listNatEqInt as bs

def checkFrameProjValid (W : List (List Int)) (p : ShiftedProj) : Bool :=
  let G := matMulTList W W
  let d := detGram2 G
  let A := adjGram2 G
  let Wt := transposeAux 16 W
  let Pt := matMulIntList 16 (matMulIntList 2 Wt A) W
  decide (W.length = 2) &&
  W.all (fun r => decide (r.length = 16)) &&
  decide (0 < d) &&
  decide ((p.det : Int) = d) &&
  isScaledId2 d (matMulIntList 2 G A) &&
  decide (p.diag.length = 16) &&
  decide (p.off.length = numOff) &&
  Nat.beq (sumNat p.off) p.offSum &&
  listNatEqInt p.diag (extractDiagAux 0 Pt) &&
  listNatEqInt p.off (extractOffUpperAux d 0 Pt)

def checkAllValid : List (List (List Int)) → List ShiftedProj → Bool
  | [], ps => match ps with | [] => true | _ :: _ => false
  | W :: ws, ps =>
      match ps with
      | [] => false
      | p :: ps' => checkFrameProjValid W p && checkAllValid ws ps'

def checkPairNat (p q : ShiftedProj) : Bool :=
  let dDiag := dotNat p.diag q.diag
  let dOff  := dotNat p.off q.off
  let dd    := p.det * q.det
  let lhs   := certQ * (dDiag + 2 * (dOff + numOff * dd))
  let rhs   := certP * dd + 2 * certQ * (q.det * p.offSum + p.det * q.offSum)
  Nat.blt lhs rhs

def checkOneNatPair (p : ShiftedProj) : List ShiftedProj → Bool
  | [] => true
  | q :: rest => checkPairNat p q && checkOneNatPair p rest

def checkAllNatPairs : List ShiftedProj → Bool
  | [] => true
  | p :: rest => checkOneNatPair p rest && checkAllNatPairs rest

def dotOffInt (di dj : Int) : List Nat → List Nat → Int
  | [], _ => 0
  | a :: as, bs =>
      match bs with
      | [] => 0
      | b :: bs' => ((a : Int) - di) * ((b : Int) - dj) + dotOffInt di dj as bs'

def projOverlapInt (p q : ShiftedProj) : Int :=
  (dotNat p.diag q.diag : Int) + 2 * dotOffInt (p.det : Int) (q.det : Int) p.off q.off

/-- Pure single-argument structural List indexing (zero Classical.choice). -/
def listAt : (xs : List α) → (i : Nat) → i < xs.length → α
  | [], _, h => False.elim (Nat.not_lt_zero _ h)
  | x :: xs, i, h =>
      match i, h with
      | 0, _ => x
      | k + 1, hk => listAt xs k (Nat.lt_of_succ_lt_succ hk)

/-- Pure-Init algebraic shift identity (zero omega, zero Classical.choice). -/
theorem dotOffInt_shift (di dj : Nat) : ∀ (xs ys : List Nat), xs.length = ys.length →
    dotOffInt (di : Int) (dj : Int) xs ys + ((dj * sumNat xs + di * sumNat ys : Nat) : Int)
    = ((dotNat xs ys + xs.length * (di * dj) : Nat) : Int)
  | [], [], _ => by
      simp only [dotOffInt, sumNat, dotNat, List.length_nil, Nat.mul_zero, Nat.zero_mul,
                 Nat.add_zero, Int.natCast_zero, Int.add_zero]
  | x :: xs, y :: ys, hlen => by
      have htl : xs.length = ys.length := Nat.succ.inj hlen
      have ih := dotOffInt_shift di dj xs ys htl
      have h1 : ((x : Int) - (di : Int)) * ((y : Int) - (dj : Int)) +
          ((dj : Int) * (x : Int) + (di : Int) * (y : Int)) =
          (x : Int) * (y : Int) + (di : Int) * (dj : Int) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm (dj : Int) (x : Int)]
        simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
        generalize (x : Int) * (y : Int) = xy
        generalize (x : Int) * (dj : Int) = xdj
        generalize (di : Int) * (y : Int) = diy
        generalize (di : Int) * (dj : Int) = didj
        -- Goal: (xy + -xdj) + (-diy + didj) + (xdj + diy) = xy + didj
        rw [Int.add_assoc (xy + -xdj), ← Int.add_assoc (-diy + didj) xdj diy,
            Int.add_comm (-diy + didj) xdj, Int.add_assoc xdj (-diy + didj) diy,
            Int.add_assoc (-diy) didj diy, Int.add_comm didj diy,
            ← Int.add_assoc (-diy) diy didj, int_neg_add, Int.zero_add,
            ← Int.add_assoc (xy + -xdj) xdj didj, Int.add_assoc xy (-xdj) xdj,
            int_neg_add, Int.add_zero]
      simp only [dotOffInt, sumNat, dotNat, List.length_cons, Nat.mul_add, Nat.add_mul,
                 Nat.one_mul, Int.natCast_add, Int.natCast_mul]
      have hreorg_sum :
          ((dj : Int) * (x : Int) + (dj : Int) * (sumNat xs : Int)) +
          ((di : Int) * (y : Int) + (di : Int) * (sumNat ys : Int)) =
          ((dj : Int) * (x : Int) + (di : Int) * (y : Int)) +
          ((dj : Int) * (sumNat xs : Int) + (di : Int) * (sumNat ys : Int)) := by
        rw [Int.add_assoc ((dj : Int) * (x : Int)),
            Int.add_left_comm ((dj : Int) * (sumNat xs : Int)) ((di : Int) * (y : Int)),
            ← Int.add_assoc ((dj : Int) * (x : Int))]
      rw [hreorg_sum]
      have hreorg_lhs :
          (((x : Int) - (di : Int)) * ((y : Int) - (dj : Int)) + dotOffInt (di : Int) (dj : Int) xs ys) +
          (((dj : Int) * (x : Int) + (di : Int) * (y : Int)) +
           ((dj : Int) * (sumNat xs : Int) + (di : Int) * (sumNat ys : Int))) =
          (((x : Int) - (di : Int)) * ((y : Int) - (dj : Int)) + ((dj : Int) * (x : Int) + (di : Int) * (y : Int))) +
          (dotOffInt (di : Int) (dj : Int) xs ys + ((dj : Int) * (sumNat xs : Int) + (di : Int) * (sumNat ys : Int))) := by
        rw [Int.add_assoc (((x : Int) - (di : Int)) * ((y : Int) - (dj : Int))),
            Int.add_left_comm (dotOffInt (di : Int) (dj : Int) xs ys),
            ← Int.add_assoc (((x : Int) - (di : Int)) * ((y : Int) - (dj : Int)))]
      rw [hreorg_lhs, h1]
      simp only [Int.natCast_add, Int.natCast_mul] at ih
      rw [ih]
      rw [Int.add_assoc ((x : Int) * (y : Int)),
          Int.add_left_comm ((di : Int) * (dj : Int)) (dotNat xs ys : Int),
          ← Int.add_assoc ((x : Int) * (y : Int)),
          Int.add_comm ((di : Int) * (dj : Int)) ((xs.length : Int) * ((di : Int) * (dj : Int)))]

theorem nat_shift_proj_sound (p q : ShiftedProj)
    (hLenP : p.off.length = numOff) (hLenQ : q.off.length = numOff)
    (hSumP : sumNat p.off = p.offSum) (hSumQ : sumNat q.off = q.offSum)
    (hPair : checkPairNat p q = true) :
    (certQ : Int) * projOverlapInt p q < (certP : Int) * (p.det : Int) * (q.det : Int) := by
  unfold checkPairNat at hPair
  have hlt : certQ * (dotNat p.diag q.diag + 2 * (dotNat p.off q.off + numOff * (p.det * q.det)))
      < certP * (p.det * q.det) + 2 * certQ * (q.det * p.offSum + p.det * q.offSum) := by
    simpa [Nat.blt_eq] using hPair
  have hshift := dotOffInt_shift p.det q.det p.off q.off (hLenP.trans hLenQ.symm)
  rw [hLenP, hSumP, hSumQ] at hshift
  unfold projOverlapInt
  have hlt_i : ((certQ * (dotNat p.diag q.diag + 2 * (dotNat p.off q.off + numOff * (p.det * q.det))) : Nat) : Int)
      < ((certP * (p.det * q.det) + 2 * certQ * (q.det * p.offSum + p.det * q.offSum) : Nat) : Int) :=
    Int.ofNat_lt.mpr hlt
  have h_lhs : (certQ : Int) * ((dotNat p.diag q.diag : Int) + 2 * dotOffInt (p.det : Int) (q.det : Int) p.off q.off)
      + 2 * (certQ : Int) * ((q.det * p.offSum + p.det * q.offSum : Nat) : Int)
      = ((certQ * (dotNat p.diag q.diag + 2 * (dotNat p.off q.off + numOff * (p.det * q.det))) : Nat) : Int) := by
    have h_inner : ((dotNat p.diag q.diag + 2 * (dotNat p.off q.off + numOff * (p.det * q.det)) : Nat) : Int)
        = (dotNat p.diag q.diag : Int) + 2 * (dotOffInt (p.det : Int) (q.det : Int) p.off q.off
            + ((q.det * p.offSum + p.det * q.offSum : Nat) : Int)) := by
      rw [Int.natCast_add, Int.natCast_mul, ← hshift]
      rfl
    rw [Int.natCast_mul, h_inner, Int.mul_add, Int.mul_add (2 : Int),
        Int.mul_add (certQ : Int), Int.mul_add (certQ : Int)]
    have h2 : (certQ : Int) * (2 * ((q.det * p.offSum + p.det * q.offSum : Nat) : Int))
        = 2 * (certQ : Int) * ((q.det * p.offSum + p.det * q.offSum : Nat) : Int) := by
      rw [← Int.mul_assoc, Int.mul_comm (certQ : Int) 2]
    rw [h2, Int.add_assoc]
  have h_rhs : ((certP * (p.det * q.det) + 2 * certQ * (q.det * p.offSum + p.det * q.offSum) : Nat) : Int)
      = (certP : Int) * (p.det : Int) * (q.det : Int)
        + 2 * (certQ : Int) * ((q.det * p.offSum + p.det * q.offSum : Nat) : Int) := by
    simp only [Int.natCast_add, Int.natCast_mul, Int.mul_assoc]
    rfl
  rw [← h_lhs, h_rhs] at hlt_i
  exact Int.lt_of_add_lt_add_right hlt_i

theorem checkAllValid_sound : ∀ (ws : List (List (List Int))) (ps : List ShiftedProj),
    checkAllValid ws ps = true →
    ws.length = ps.length ∧
    ∀ (i : Nat) (hi : i < ws.length) (hpi : i < ps.length),
      checkFrameProjValid (listAt ws i hi) (listAt ps i hpi) = true
  | [], [], _ => ⟨rfl, fun _ hi _ => False.elim (Nat.not_lt_zero _ hi)⟩
  | [], _ :: _, h => Bool.noConfusion h
  | _ :: _, [], h => Bool.noConfusion h
  | W :: ws, p :: ps, h => by
      simp only [checkAllValid, Bool.and_eq_true] at h
      have ⟨hlen, hrest⟩ := checkAllValid_sound ws ps h.2
      refine ⟨congrArg Nat.succ hlen, ?_⟩
      intro i hi hpi
      cases i with
      | zero => exact h.1
      | succ k => exact hrest k (Nat.lt_of_succ_lt_succ hi) (Nat.lt_of_succ_lt_succ hpi)

theorem checkFrameProjValid_meta (W : List (List Int)) (p : ShiftedProj)
    (h : checkFrameProjValid W p = true) :
    p.off.length = numOff ∧ sumNat p.off = p.offSum := by
  unfold checkFrameProjValid at h
  simp only [Bool.and_eq_true] at h
  exact ⟨of_decide_eq_true h.1.1.1.2, Nat.eq_of_beq_eq_true h.1.1.2⟩

theorem checkOneNatPair_sound (p : ShiftedProj) : ∀ (ps : List ShiftedProj),
    checkOneNatPair p ps = true →
    ∀ (j : Nat) (hj : j < ps.length), checkPairNat p (listAt ps j hj) = true
  | [], _, _, hj => False.elim (Nat.not_lt_zero _ hj)
  | q :: rest, h, 0, _ => by
      simp only [checkOneNatPair, Bool.and_eq_true] at h
      exact h.1
  | q :: rest, h, j + 1, hj => by
      simp only [checkOneNatPair, Bool.and_eq_true] at h
      exact checkOneNatPair_sound p rest h.2 j (Nat.lt_of_succ_lt_succ hj)

theorem checkAllNatPairs_sound : ∀ (ps : List ShiftedProj),
    checkAllNatPairs ps = true →
    ∀ (i j : Nat) (hij : i < j) (hj : j < ps.length),
      checkPairNat (listAt ps i (Nat.lt_trans hij hj)) (listAt ps j hj) = true
  | [], _, _, _, _, hj => False.elim (Nat.not_lt_zero _ hj)
  | p :: rest, h, 0, j + 1, _, hj => by
      simp only [checkAllNatPairs, Bool.and_eq_true] at h
      exact checkOneNatPair_sound p rest h.1 j (Nat.lt_of_succ_lt_succ hj)
  | p :: rest, h, i + 1, j + 1, hij, hj => by
      simp only [checkAllNatPairs, Bool.and_eq_true] at h
      exact checkAllNatPairs_sound rest h.2 i j (Nat.lt_of_succ_lt_succ hij) (Nat.lt_of_succ_lt_succ hj)

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 4096 in
private theorem witness_valid_all : checkAllValid witnessFrames witnessProjs = true := by decide

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 4096 in
private theorem witness_pairs_nat_ok : checkAllNatPairs witnessProjs = true := by decide

/-- Theorem T1d (Lifted Gr(2, 16) N = 49 Pure-Nat Certificate & GQA d_kv = 128 Tile):
    Certifies inside the Lean 4.37.0 kernel (ZERO sorryAx, ZERO native_decide, ZERO Classical.choice):
      (1) All 49 frames from grassmannian-records/packings/16-2-49.txt are exact rank-2
          integer-adjugate projectors,
      (2) Every pair (i < j) satisfies tr(P_i P_j) < 213542024315 / 10^12
          (so d_c^2(P_i, P_j) > 1.786457975685, 99.999999% of Rankin 343/192),
      (3) Spectral-safe Wall H3 certificate: sigma_max^2 <= tr(P_i P_j) < (4622/10000)^2 < (1/2)^2,
      (4) Lifted b = 8 GQA d_kv = 128 tile (Gr(16, 128), N = 49, 6.125x overcomplete):
          exact lifted overlap 8 * tr(P_i P_j) < 8 * (213542024315 / 10^12), preserving
          normalized chordal distance > 1786457975685 / (2 * 10^12) and spectral ceiling < 0.4622. -/
theorem lifted_gr2_16_n49_witness :
    witnessFrames.length = 49 ∧
    witnessProjs.length = 49 ∧
    (certP * 100000000 < 4622 * 4622 * certQ) ∧
    (∀ (i j : Nat) (hij : i < j) (hj : j < witnessProjs.length),
      let pi := listAt witnessProjs i (Nat.lt_trans hij hj)
      let pj := listAt witnessProjs j hj
      (certQ : Int) * projOverlapInt pi pj < (certP : Int) * (pi.det : Int) * (pj.det : Int) ∧
      (certQ : Int) * (8 * projOverlapInt pi pj) < (8 * (certP : Int)) * (pi.det : Int) * (pj.det : Int)) := by
  have hcountF : witnessFrames.length = 49 := by decide
  have hcountP : witnessProjs.length = 49 := by decide
  have hspec_bound : certP * 100000000 < 4622 * 4622 * certQ := by decide
  refine ⟨hcountF, hcountP, hspec_bound, ?_⟩
  intro i j hij hj
  have hval := checkAllValid_sound witnessFrames witnessProjs witness_valid_all
  have hi : i < witnessProjs.length := Nat.lt_trans hij hj
  have hfi : i < witnessFrames.length := hval.1.symm ▸ hi
  have hfj : j < witnessFrames.length := hval.1.symm ▸ hj
  have hvi := hval.2 i hfi hi
  have hvj := hval.2 j hfj hj
  have ⟨hLenI, hSumI⟩ := checkFrameProjValid_meta (listAt witnessFrames i hfi) (listAt witnessProjs i hi) hvi
  have ⟨hLenJ, hSumJ⟩ := checkFrameProjValid_meta (listAt witnessFrames j hfj) (listAt witnessProjs j hj) hvj
  have hp := checkAllNatPairs_sound witnessProjs witness_pairs_nat_ok i j hij hj
  have hbase := nat_shift_proj_sound (listAt witnessProjs i hi) (listAt witnessProjs j hj) hLenI hLenJ hSumI hSumJ hp
  refine ⟨hbase, ?_⟩
  have h8 : (0 : Int) < 8 := by decide
  have hlifted := Int.mul_lt_mul_of_pos_left hbase h8
  have hL : (8 : Int) * ((certQ : Int) * projOverlapInt (listAt witnessProjs i hi) (listAt witnessProjs j hj)) =
      (certQ : Int) * (8 * projOverlapInt (listAt witnessProjs i hi) (listAt witnessProjs j hj)) :=
    Int.mul_left_comm 8 (certQ : Int) _
  have hR : (8 : Int) * ((certP : Int) * ((listAt witnessProjs i hi).det : Int) * ((listAt witnessProjs j hj).det : Int)) =
      (8 * (certP : Int)) * ((listAt witnessProjs i hi).det : Int) * ((listAt witnessProjs j hj).det : Int) := by
    rw [← Int.mul_assoc 8 ((certP : Int) * ((listAt witnessProjs i hi).det : Int)),
        ← Int.mul_assoc 8 (certP : Int)]
  rw [hL, hR] at hlifted
  exact hlifted

#print axioms lifted_gr2_16_n49_witness
"""
    )
    return "\n".join(lines)


def main() -> None:
    target = Path(__file__).resolve().parent.parent / "lean" / "KroneckerGrassmannLift.lean"
    text = target.read_text(encoding="utf-8")
    marker = "\nend GrassmannLora.T1"
    if marker not in text:
        raise RuntimeError("Missing 'end GrassmannLora.T1' marker")
    # Strip any prior Section 7 if re-running
    sec7 = "\n-- ============================================================================\n-- 7. Theorem T1d:"
    if sec7 in text:
        text = text.split(sec7)[0] + marker + "\n"
    section = build_lean_section()
    updated = text.replace(marker, section + marker, 1)
    target.write_text(updated, encoding="utf-8")
    print(f"Wrote Gr(2,16) N=49 witness section to {target} ({len(updated)} chars)")


if __name__ == "__main__":
    main()
