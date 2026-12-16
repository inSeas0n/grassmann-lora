/-
  NEGATIVE CONTROL #7 (MUST FAIL WITH rc = 1 UNDER lean -D warningAsError=true -D warn.sorry=true):
  Omits the r_s * b_hi high-precision safety-fiber bit cost (r_s = 4 @ 8b + 124 @ 2b)
  and falsely claims effective bitrate stays <= uniform 2.000 bpd (256 bits/vec).
  Must be rejected by Lean 4.37.0 kernel (Wall H4).
-/

def kvTotalBits (d rs bhi blo metaBits : Nat) : Nat :=
  rs * bhi + (d - rs) * blo + metaBits

theorem neg_free_safety_fiber_bits :
    kvTotalBits 128 4 8 2 0 ≤ 128 * 2 := by
  decide
